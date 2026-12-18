"""Phase 2. Fixed-budget ablations matched to the archived Phase 1 cohort."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from evaluate_reverse_transfer import inventory, require
from train_source_cnn import (BATCH, CLASSES, OUTPUTS, PER_PERSON, PHOTO, REST,
                              build_cache, checksum, class_weights, verify_raw)
from train_spectral_cdan import (augment_eeg, close_memmap, make_dual_model,
                                 sample_per_person)

from train_controlled_da import split, evaluate
from train_spectral_cdan import coral_loss, entropy_vec

REFERENCE = OUTPUTS / "controlled_da" / "20261218T114424864886Z_full"
# Entropy reweighting, covariance alignment, information maximisation.
OPTIONS = {
    "dann_lambda0": (False, False, False),
    "cdan_entropy": (True, False, False),
    "cdan_coral": (False, True, False),
    "cdan_im": (False, False, True),
    "cdan_coral_im": (False, True, True),
    "cdan_entropy_coral_im": (True, True, True),
}
ARMS = tuple(OPTIONS)
SEEDS = (42, 137, 271, 509, 811)
EPOCHS = 25
FOLDS = range(1, 6)


def validate(data, people, reference):
    expected = dict(status="complete", mode="full", epochs=EPOCHS, seeds=list(SEEDS),
                    folds=list(FOLDS), batch=BATCH, draws_per_person=PER_PERSON,
                    lr=0.0005, weight_decay=0.02, label_smoothing=0.05, domain_weight=0.5)
    for key, value in expected.items():
        require(reference[key] == value, f"Phase 1 mismatch: {key}")
    for name, frame in [("windows", data), ("participant_folds", people)]:
        pd.testing.assert_frame_equal(frame.reset_index(drop=True),
                                      pd.read_csv(REFERENCE / (name + ".csv")), check_dtype=False)
    audit = []
    for fold in FOLDS:
        src, tgt, test = split(data, fold)
        require(set(src.index).isdisjoint(tgt.index) and
                set(src.index).union(tgt.index).isdisjoint(test.index), "Window overlap")
        require(data.loc[src.index, "dataset"].eq(REST).all() and
                data.loc[tgt.index, "dataset"].eq(PHOTO).all(), "Wrong domain")
        for sid in people.subject:
            training = sid in set(src.subject)
            require(training == (sid in set(tgt.subject)) and
                    training != (sid in set(test.subject)), "Subject leakage")
            audit.append(dict(fold=fold, subject=sid, source_train=training,
                              unlabeled_target_train=training, held_out=not training))
    return pd.DataFrame(audit)


def train(cache, src, tgt, arm, seed, epochs, device):
    entropy, coral, im = OPTIONS[arm]
    control = arm == "dann_lambda0"
    require(tgt is not None and set(tgt.subject) == set(src.subject), "Invalid target")
    torch.manual_seed(seed)
    model = make_dual_model(torch, mode="dann" if control else "cdan")
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00005)
    weights = class_weights(torch, src, device, True)
    labels = np.full(len(cache), -1, dtype=np.int64)
    labels[src.index] = pd.Categorical(src.diagnosis, categories=CLASSES).codes
    groups = [g.index.to_numpy() for _, g in src.groupby("subject")]
    rng = np.random.default_rng(seed)
    require(list(tgt.columns) == ["subject"] and (labels[tgt.index] == -1).all(),
            "Target labels or overlapping indices")
    targets = [g.index.to_numpy() for _, g in tgt.groupby("subject")]
    trng = np.random.default_rng(seed + 10000)
    counts = src.drop_duplicates("subject").diagnosis.value_counts().loc[CLASSES]
    prior = torch.tensor(counts.to_numpy()/counts.sum(), dtype=torch.float32, device=device)
    history = []
    for epoch in range(epochs):
        source_ids = sample_per_person(groups, rng, PER_PERSON)
        target_ids = sample_per_person(targets, trng, PER_PERSON)
        require(len(target_ids) == len(source_ids), "Unequal domain counts")
        batches = (len(source_ids) + BATCH - 1) // BATCH
        sums = torch.zeros(4, device=device)
        for step, start in enumerate(range(0, len(source_ids), BATCH)):
            # Match source augmentation and dropout even when domain heads consume RNG.
            update = epoch * batches + step
            stream = seed * 100000 + update
            if device.type == "cuda":
                torch.cuda.manual_seed(stream)
            else:
                torch.manual_seed(stream)
            ids = source_ids[start:start+BATCH]
            n = len(ids)
            opt.zero_grad(set_to_none=True)
            zs = model.encode(augment_eeg(torch, torch.from_numpy(cache[ids]).to(device)))
            logits = model.diagnosis(zs)
            diagnosis = F.cross_entropy(logits, torch.from_numpy(labels[ids]).to(device),
                                        weight=weights, label_smoothing=0.05)
            x = torch.from_numpy(cache[target_ids[start:start+n]]).to(device)
            zt = model.encode(augment_eeg(torch, x))
            z = torch.cat([zs, zt])
            strength = 2 / (1 + np.exp(-10 * update / max(1, epochs*batches-1))) - 1
            if control:
                strength = 0.0
            rev = z.detach() - float(strength) * (z - z.detach())
            if not control:
                target_logits = model.diagnosis(zt)
                probs = torch.cat([logits, target_logits]).detach().softmax(1)
                rev = (rev.unsqueeze(2) * probs.unsqueeze(1)).flatten(1)
            domains = torch.arange(2, device=device).repeat_interleave(n)
            domain_logits = model.domain(rev)
            if entropy:
                confidence = 1 + (-entropy_vec(torch, probs)).exp()
                w = torch.cat([part / part.mean() for part in confidence.chunk(2)])
                domain = (F.cross_entropy(domain_logits, domains, reduction="none") * w).mean()
            else:
                domain = F.cross_entropy(domain_logits, domains)
            covariance = coral_loss(torch, zs, zt) if coral else diagnosis.new_zeros(())
            information = diagnosis.new_zeros(())
            if im:
                # Only predicted target probabilities and training-source class proportions.
                pt = target_logits.softmax(1)
                avg = pt.mean(0)
                kl = (avg * (avg.clamp_min(1e-8).log() - prior.log())).sum()
                information = 0.5 * entropy_vec(torch, pt).mean() + kl
            loss = diagnosis + 0.5 * domain + float(strength) * (covariance + 0.2 * information)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            sums += torch.stack([diagnosis.detach(), domain.detach(), covariance.detach(), information.detach()]) * n
        scheduler.step()
        a, b, c, d = (sums / len(source_ids)).tolist()
        history.append(dict(epoch=epoch+1, diagnosis_loss=a, domain_loss=b,
                            coral_loss=c, im_loss=d, lambda_last=float(strength)))
    return model, history


def report(pred, out, smoke):
    keys = ["arm", "condition", "seed"]
    scores = []
    for key, g in pred.groupby(keys):
        require(g.subject.is_unique and (smoke or len(g) == 73), "Invalid OOF coverage")
        row = dict(zip(keys, key))
        row["accuracy"] = (g.prediction == g.diagnosis).mean()
        row["participants"] = len(g)
        for c in CLASSES:
            actual, guessed = g.diagnosis == c, g.prediction == c
            tp = (actual & guessed).sum()
            row["precision_"+c] = tp / max(1, guessed.sum())
            row["recall_"+c] = tp / actual.sum()
            row["f1_"+c] = 2 * tp / (actual.sum() + guessed.sum())
        for metric in ("precision", "recall", "f1"):
            row["macro_"+metric] = np.mean([row[metric+"_"+c] for c in CLASSES])
        row["balanced_accuracy"] = row["macro_recall"]
        scores.append(row)
    metrics = pd.DataFrame(scores)
    require(len(metrics) == (18 if smoke else 90), "Incomplete run")
    pred.to_csv(out/"participant_predictions.csv", index=False)
    metrics.to_csv(out/"metrics.csv", index=False)
    summary = metrics.drop(columns=["seed", "participants"]).groupby(keys[:2]).agg(["mean","std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(out/"summary.csv")
    print(summary[["balanced_accuracy_mean", "balanced_accuracy_std", "macro_f1_mean"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true")
    group.add_argument("--smoke", action="store_true", help="One fold, seed and epoch per arm")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    data, people, _ = inventory()
    reference = json.loads((REFERENCE/"run.json").read_text())
    audit = validate(data, people, reference)
    print("Checked 73 paired participants, five disjoint splits, 24829 rest and 255 photic windows.")
    if not (args.train or args.smoke):
        return
    device = torch.device(args.device)
    require(args.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    seeds = SEEDS[:1] if args.smoke else SEEDS
    epochs = 1 if args.smoke else EPOCHS
    folds = [1] if args.smoke else list(FOLDS)
    tag = "smoke" if args.smoke else "full"
    out = OUTPUTS/"controlled_da_ablations"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_")+tag)
    out.mkdir(parents=True)
    print(out, flush=True)
    raw = verify_raw(data)
    require(raw == reference["raw"], "Phase 1 raw files changed")
    audit.to_csv(out/"split_audit.csv", index=False)
    data.to_csv(out/"windows.csv", index=False)
    people.to_csv(out/"participant_folds.csv", index=False)
    config = dict(reference=REFERENCE.name, options=OPTIONS,
                  option_order=["entropy", "coral", "im"], coral_weight=1., im_weight=0.2,
                  status="running", mode=tag, arms=ARMS, seeds=seeds, folds=folds, epochs=epochs,
                  device=torch.cuda.get_device_name() if args.device=="cuda" else "cpu",
                  torch=torch.__version__, raw=raw, script=checksum(Path(__file__)),
                  batch=BATCH, draws_per_person=PER_PERSON, domain_weight=0.5,
                  lr=0.0005, weight_decay=0.02, label_smoothing=0.05)
    manifest = out/"run.json"
    manifest.write_text(json.dumps(config, indent=2))
    print(f"Verified {len(raw)} files. Building EEG cache.", flush=True)
    path = out/"windows.bin"
    cache, channels = build_cache(data, path)
    predictions, histories = [], []
    try:
        require(list(channels) == reference["channels"], "Channel mismatch")
        for fold in folds:
            src, tgt, test = split(data, fold)
            for seed in seeds:
                for arm in ARMS:
                    start = time.perf_counter()
                    init = seed * 10 + fold
                    model, history = train(cache, src, tgt,
                                           arm, init, epochs, device)
                    name = f"{arm}_fold{fold}_seed{seed}"
                    torch.save(model.state_dict(), out/(name+".pt"))
                    fields = dict(arm=arm, seed=seed, fold=fold, initialization=init)
                    histories.extend(dict(**fields, **h) for h in history)
                    predictions.append(evaluate(model, cache, test, device).assign(**fields))
                    print(f"[{len(predictions)}/{len(folds)*len(seeds)*len(ARMS)}] {name} complete in {time.perf_counter()-start:.1f}s", flush=True)
                    del model
    finally:
        close_memmap(cache)
        path.unlink()
    pd.DataFrame(histories).to_csv(out/"history.csv", index=False)
    report(pd.concat(predictions, ignore_index=True), out, args.smoke)
    manifest.write_text(json.dumps(dict(config, status="complete", channels=list(channels)), indent=2))
    print("Completed", out)


if __name__ == "__main__":
    main()
