"""Fit a participant-level absolute bandpower correction to frozen packed model log probabilities."""
import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.signal import periodogram
from scipy.special import logsumexp, softmax

from evaluate_frozen_photic import KEY, manifests
from train_bandpower_baseline import BANDS, FS, OUTPUTS, PHOTO, REST, ROOT, checksum, inputs, verify_raw
from train_spectral_cdan import (CLASSES, SEED, build_cache, close_memmap, fit_fold, make_dual_model,
                                 predict_models, recalls)

REFERENCE = ROOT / "results/spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full"


def band_features(cache):
    pieces = []
    for start in range(0, len(cache), 64):
        f, power = periodogram(cache[start:start+64].astype(float)*20, fs=FS, window="hann", axis=-1)
        bands = []
        for lo, hi in BANDS:
            mask = (f >= lo) & ((f <= hi) if hi == 45 else (f < hi))
            bands.append(np.log(np.maximum(power[..., mask].sum(axis=-1)*(f[1]-f[0]), 1e-12)))
        pieces.append(np.concatenate(bands, axis=1))
    return pd.DataFrame(np.vstack(pieces))


def participant_inputs(cache, features, rows, models, device):
    pred, _ = predict_models(torch, models, cache, rows, device)
    pred = pred.set_index("subject").sort_index()
    x = features.loc[rows.index].groupby(rows.subject).mean().loc[pred.index].to_numpy()
    offset = np.log(pred[CLASSES].to_numpy(dtype=float).clip(1e-10))
    return pred, x, offset


def fit_branch(x, offset, targets, weights):
    def objective(vector):
        coef = vector.reshape(x.shape[1], len(CLASSES))
        z = offset + x @ coef
        loss = weights @ (logsumexp(z, axis=1) - (targets*z).sum(axis=1))
        grad = x.T @ ((softmax(z, axis=1)-targets)*weights[:, None]) + coef
        return loss + 0.5*np.square(coef).sum(), grad.ravel()
    opt = minimize(objective, np.zeros(x.shape[1]*len(CLASSES)), jac=True, method="L-BFGS-B",
                   options={"maxiter":1000})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.reshape(x.shape[1], -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    data = pd.concat([inputs().query("dataset==@REST"), manifests().query("layout=='packed'")], ignore_index=True)
    raw_hashes = verify_raw(data)
    saved = pd.read_csv(REFERENCE/"participant_predictions.csv").query("condition=='photic'").set_index("subject")
    record = json.loads((REFERENCE/"run.json").read_text())
    labels = pd.Categorical(data.diagnosis,categories=CLASSES).codes.astype("int64")
    labels[data.dataset.eq(PHOTO)] = -1
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ("_smoke" if args.smoke else "_full")
    out = OUTPUTS/"packed_absolute_bandpower"/name
    out.mkdir(parents=True)
    frames = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(data, Path(tmp)/"windows.bin")
        try:
            assert channels == record["channels"] and CLASSES.tolist() == record["classes"]
            features = band_features(cache)
            for fold in ([1] if args.smoke else range(1,6)):
                source = data[data.test_fold.ne(fold) & data.dataset.eq(REST)]
                photo = data[data.test_fold.ne(fold) & data.dataset.eq(PHOTO)]
                test = data[data.test_fold.eq(fold) & data.dataset.eq(PHOTO)]
                assert set(photo.subject)==set(source.subject) and set(photo.subject).isdisjoint(test.subject)
                states = torch.load(REFERENCE/f"fold_{fold}.pt",map_location="cpu",weights_only=True)
                assert set(states)=={f"seed_{i}" for i in range(3)}
                models, teacher_probs = [], []
                for i in range(3):
                    model = make_dual_model(torch, mode="paired_distill")
                    model.load_state_dict(states[f"seed_{i}"])
                    models.append(model.to(device))
                    teacher, _ = fit_fold(torch,cache,source,None,None,labels,1 if args.smoke else 8,
                                          device,SEED+fold*100+i+50000,mode="source_only",
                                          balanced=True,lr=record["learning_rate"])
                    probs, _ = predict_models(torch,[teacher],cache,source,device)
                    teacher_probs.append(probs.set_index("subject")[CLASSES])
                    del teacher
                ps, xs, os = participant_inputs(cache,features,source,models,device)
                pt, xt, ot = participant_inputs(cache,features,photo,models,device)
                pd.testing.assert_index_equal(ps.index,pt.index)
                mean, scale = xs.mean(0), xs.std(0)
                scale[scale<1e-12] = 1
                hard = pd.get_dummies(pd.Categorical(ps.diagnosis,categories=CLASSES)).to_numpy(float)
                soft = np.mean([p.loc[pt.index].to_numpy() for p in teacher_probs],axis=0)
                weights = len(ps)/(3*ps.diagnosis.map(ps.diagnosis.value_counts()).to_numpy())
                coef = fit_branch((np.vstack([xs,xt])-mean)/scale,np.vstack([os,ot]),
                                  np.vstack([hard,soft]),np.r_[weights,np.ones(len(pt))])
                np.savez(out/f"fold_{fold}.npz",mean=mean,scale=scale,coef=coef)
                rates = test[test.nominal_hz.isin([10,15])]
                n_rates = rates.groupby("subject").nominal_hz.nunique()
                for layout, rows in [("all_rates",test),("10_15",rates[rates.subject.isin(n_rates[n_rates.eq(2)].index)])]:
                    p,x,z = participant_inputs(cache,features,rows,models,device)
                    if layout=="all_rates":
                        original = saved.loc[p.index]
                        pd.testing.assert_series_equal(p.windows,original.windows)
                        assert p.prediction.equals(original.prediction)
                        np.testing.assert_allclose(np.exp(z),original[CLASSES],atol=.001,rtol=0)
                    p["flat"] = p.prediction
                    prob = softmax(z+((x-mean)/scale)@coef,axis=1)
                    p[CLASSES.tolist()] = prob
                    p["prediction"] = CLASSES[prob.argmax(1)]
                    frames.append(p.reset_index().assign(layout=layout))
                print(f"Completed fold {fold}",flush=True)
        finally:
            close_memmap(cache)
    predictions = pd.concat(frames,ignore_index=True)
    predictions.to_csv(out/"participant_predictions.csv",index=False)
    reports = {}
    for layout,p in predictions.groupby("layout"):
        new,old = recalls(p),recalls(p.assign(prediction=p.flat))
        delta = p.prediction.eq(p.diagnosis).astype(int)-p.flat.eq(p.diagnosis).astype(int)
        rng = np.random.default_rng(42)
        draws = [rng.choice(v.to_numpy(),(20000,len(v))).mean(axis=1) for _,v in delta.groupby(p.diagnosis)]
        reports[layout] = dict(participants=len(p),windows=int(p.windows.sum()),flat_ba=old.mean(),
                               branch_ba=new.mean(),gain=(new-old).mean(),recalls=new.to_dict(),
                               ci95=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist(),
                               corrected=int(delta.eq(1).sum()), newly_incorrect=int(delta.eq(-1).sum()))
    (out/"comparison.json").write_text(json.dumps(reports,indent=2))
    (out/"run.json").write_text(json.dumps(dict(reference=str(REFERENCE.relative_to(ROOT)),ridge=1,
        teacher_epochs=1 if args.smoke else 8,bands=BANDS,channels=channels,device=str(device),
        torch_version=str(torch.__version__),script_sha256=checksum(Path(__file__)),raw_sha256=raw_hashes),indent=2))
    print(json.dumps(reports,indent=2))
    print(out)


if __name__ == "__main__":
    main()
