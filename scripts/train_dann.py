"""Source-trained diagnosis head with adversarial adaptation on unlabeled photic EEG."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_source_cnn import (
    BATCH, PER_PERSON, PHOTO, REST, SEED, checksum, inputs, make_model,
    matched_rest, predict, recalls, run,
)

MAX_EPOCHS = 20


def domain_model(torch):
    nn = torch.nn

    class DomainModel(nn.Module):
        def __init__(self):
            super().__init__()
            cnn = make_model(torch)
            self.encoder = cnn[:-2]
            self.diagnosis = cnn[-2:]
            self.domain = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 2))

        def forward(self, x):
            return self.diagnosis(self.encoder(x))

    return DomainModel()


def epoch_indices(groups, rng):
    indices = np.concatenate([rng.choice(ids, PER_PERSON, replace=len(ids)<PER_PERSON) for ids in groups])
    rng.shuffle(indices)
    return indices


def adaptation_rows(photo_ids, source):
    rows = photo_ids[photo_ids.subject.isin(source.subject)]
    if set(rows.subject) != set(source.subject):
        raise ValueError("Missing paired target data for development subjects")
    return rows


def fitter(photo_ids, lambda_zero=False, balanced=False):
    def fit(torch, cache, source, validation, labels, epochs, device, seed):
        target = adaptation_rows(photo_ids, source)
        if validation is not None and set(target.subject).intersection(validation.subject):
            raise ValueError("Validation subject present in adaptation data")
        assert (labels[source.index] >= 0).all() and (labels[target.index] == -1).all()
        torch.manual_seed(seed)
        source_rng = np.random.default_rng(seed)
        target_rng = np.random.default_rng(seed + 10000)
        model = domain_model(torch).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        from train_source_cnn import class_weights
        weights = class_weights(torch, source, device, balanced)
        source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
        target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")]
        history = []
        for epoch in range(epochs):
            model.train()
            src = epoch_indices(source_groups, source_rng)
            tgt = epoch_indices(target_groups, target_rng)
            batches = (len(src)+BATCH-1)//BATCH
            totals = torch.zeros(2, device=device)
            for step, start in enumerate(range(0,len(src),BATCH)):
                a, b = src[start:start+BATCH], tgt[start:start+BATCH]
                n = len(a)
                x = torch.from_numpy(cache[np.concatenate([a,b])]).to(device)
                z = model.encoder(x)
                disease = model.diagnosis(z[:n])
                progress = (epoch*batches+step)/(MAX_EPOCHS*batches-1)
                strength = 0.0 if lambda_zero else 2/(1+np.exp(-10*progress))-1
                # Identity in the forward pass, gradient -strength in the encoder.
                reversed_z = z.detach() - strength*(z-z.detach())
                domain = model.domain(reversed_z)
                domain_ids = torch.arange(2,device=device).repeat_interleave(n)
                ce = torch.nn.functional.cross_entropy
                source_loss = ce(disease, torch.from_numpy(labels[a]).to(device), weight=weights)
                domain_loss = ce(domain, domain_ids)
                optimizer.zero_grad(set_to_none=True)
                (source_loss+domain_loss).backward()
                optimizer.step()
                totals += torch.stack([source_loss.detach(),domain_loss.detach()])*n
            if validation is not None:
                score = recalls(predict(torch,model,cache,validation,device)).mean()
                s_loss,d_loss = (totals/len(src)).tolist()
                history.append(dict(epoch=epoch+1,balanced_accuracy=score,source_loss=s_loss,
                                    domain_loss=d_loss,lambda_last=strength))
        return model, history
    return fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--train",action="store_true")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--lambda-zero",action="store_true",help="Fix encoder domain gradient to zero throughout training.")
    parser.add_argument("--balance-classes",action="store_true",help="Use inverse participant-class weights for source diagnosis loss.")
    args = parser.parse_args()
    data = inputs()
    matched = matched_rest(data)
    photo = data.loc[data.dataset.eq(PHOTO), ["subject","test_fold"]]
    pd.testing.assert_series_equal(matched.groupby("subject").size(),photo.groupby("subject").size())
    for outer in sorted(data.test_fold.unique()):
        dev = data[data.test_fold.ne(outer) & data.dataset.eq(REST)]
        for inner in sorted(dev.test_fold.unique()):
            adaptation = adaptation_rows(photo,dev[dev.test_fold.ne(inner)])
            if adaptation.test_fold.isin([inner,outer]).any():
                raise ValueError("Participant split violation")
    print(f"Validated 20 inner splits and {len(matched)} matched resting windows.",flush=True)
    if args.train or args.smoke:
        config = dict(method="DANN", domain_head="48-32-2 ReLU", batch_per_domain=BATCH,
                      class_balanced_loss=args.balance_classes, lambda_schedule="constant zero" if args.lambda_zero else "2/(1+exp(-10*p))-1; fixed 20-epoch step horizon",
                      domain_loss_weight=1, target_sampler_seed_offset=10000,
                      target_labels="withheld for fitting and selection", batchnorm="mixed source and target",
                      selection="mean inner source validation participant balanced accuracy; earliest maximum",
                      dann_script_sha256=checksum(Path(__file__)))
        experiment = "dann" + ("_lambda0" if args.lambda_zero else "") + ("_balanced" if args.balance_classes else "")
        run(data,matched,args.smoke,args.device,fit_fn=fitter(photo,args.lambda_zero,args.balance_classes),
            experiment=experiment,extra_config=config)


if __name__=="__main__":
    main()
