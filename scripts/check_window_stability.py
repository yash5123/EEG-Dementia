"""Check sensitivity of held-out photic predictions to removing one recorded window."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from train_dann import domain_model
from train_source_cnn import BATCH, CLASSES, PHOTO, build_cache, inputs, make_model, verify_raw


def omissions(prob):
    if len(prob) == 1:
        return []
    return CLASSES[((prob.sum(axis=0)-prob)/(len(prob)-1)).argmax(axis=1)]


def analyze(folder, kind, device):
    import torch
    data = inputs().query("dataset == @PHOTO").reset_index(drop=True)
    verify_raw(data)
    saved = pd.read_csv(folder/"participant_predictions.csv").query("condition=='photic'").set_index("subject")
    if not saved.index.is_unique or set(saved.index)!=set(data.subject):
        raise ValueError("Expected a full five-fold run")
    details, people = [], []
    with tempfile.TemporaryDirectory() as tmp:
        cache, _ = build_cache(data, Path(tmp)/"photic.bin")
        try:
            for fold, rows in data.groupby("test_fold"):
                model = (domain_model(torch) if kind=="dann" else make_model(torch)).to(device)
                model.load_state_dict(torch.load(folder/f"fold_{fold}.pt",map_location=device,weights_only=True))
                model.eval()
                with torch.inference_mode():
                    chunks = []
                    for offset in range(0,len(rows),BATCH):
                        ids = rows.index[offset:offset+BATCH].to_numpy()
                        chunks.append(model(torch.from_numpy(cache[ids]).to(device)).softmax(1).cpu().numpy())
                probs = pd.DataFrame(np.concatenate(chunks), index=rows.index,columns=CLASSES)
                for sid, g in rows.groupby("subject"):
                    prob = probs.loc[g.index].to_numpy(dtype=float)
                    avg = prob.mean(axis=0)
                    original = CLASSES[avg.argmax()]
                    prior = saved.loc[sid]
                    np.testing.assert_allclose(avg, prior[CLASSES].to_numpy(dtype=float),atol=1e-4,rtol=1e-4)
                    assert prior.prediction==original and prior.test_fold==fold and prior.windows==len(g)
                    altered = omissions(prob)
                    flips = 0
                    for row, new in zip(g.itertuples(), altered):
                        flips += int(new!=original)
                        details.append(dict(subject=sid,fold=fold,diagnosis=row.diagnosis,start_sample=row.start_sample,
                                            end_sample=row.end_sample,nominal_hz=row.nominal_hz,
                                            prediction=original,after_omission=new,changed=new!=original))
                    people.append(dict(subject=sid,diagnosis=prior.diagnosis,windows=len(g),eligible=len(g)>1,
                                       omissions=len(altered),flips=flips if len(g)>1 else None))
        finally:
            del cache
    pd.DataFrame(details).to_csv(folder/"window_omissions.csv",index=False)
    summary = pd.DataFrame(people)
    summary.to_csv(folder/"participant_stability.csv",index=False)
    print(f"{int(summary.flips.gt(0).sum())} of {int(summary.eligible.sum())} assessable participants changed prediction at least once.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=["cnn","dann"])
    parser.add_argument("run_folder",type=Path)
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args = parser.parse_args()
    analyze(args.run_folder,args.model,args.device)
