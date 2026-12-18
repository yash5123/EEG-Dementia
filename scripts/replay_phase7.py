"""Replay all frozen Phase 7 predictions from local raw EEG without fitting models."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
from phase6b_alignment import audit, load, COLS
from phase6b_statistics import C, OUT
from evaluate_reverse_transfer import inventory, require
from train_source_cnn import verify_raw, build_cache, checksum
from train_spectral_cdan import close_memmap
from train_controlled_da import evaluate


def main():
    data, people, _ = inventory()
    jobs, meta, _ = audit(data, people)
    hashes = pd.read_csv(C/'fold_alignment.csv').set_index(['arm','fold','seed']).sha256
    require(verify_raw(data)==meta['raw'], 'Raw EEG hash mismatch')
    print('Raw file and split checks passed',flush=True)
    results = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with TemporaryDirectory(dir=OUT) as temp:
        cache, channels = build_cache(data,Path(temp)/'windows.bin')
        try:
            require(list(channels)==meta['channels'], 'Channel mismatch')
            for path, arm, fold, seed, ref in jobs:
                require(checksum(path)==hashes.loc[arm,fold,seed], 'Checkpoint mismatch')
                model = load(path,arm,device)
                pred = evaluate(model,cache,data[data.test_fold==fold],device)
                key = ['subject','condition','diagnosis','test_fold']
                x,y = [frame.set_index(key).sort_index() for frame in (pred,ref)]
                require(x.index.equals(y.index) and x.index.is_unique, 'Participant mismatch')
                error = np.abs(x[COLS].to_numpy()-y[COLS].to_numpy()).max()
                require(error < (1e-4 if device.type=='cuda' else 1e-3) and
                        (x.prediction==y.prediction).all(),f'Replay failed {path.name}: {error}')
                results.append(dict(arm=arm,fold=fold,seed=seed,device=str(device),rows=len(x),
                                    max_probability_error=error,changed_labels=0))
                if len(results)%25==0:
                    print(len(results),'of',len(jobs),flush=True)
        finally:
            close_memmap(cache)
    frame = pd.DataFrame(results)
    require(frame.rows.sum()==12045,'Incomplete replay')
    dest = OUT/'phase7_replay.csv'
    frame.to_csv(dest,index=False)
    print(dest,frame.max_probability_error.max())


if __name__=='__main__':
    main()
