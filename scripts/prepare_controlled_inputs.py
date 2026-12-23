"""Regenerate controlled-study inputs locally from the two original OpenNeuro snapshots."""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat

from audit_photic_coverage import condition_intervals, clear, qc
from eeg_signal import ROOT, FS, prepare_signal, runs
from train_bandpower_baseline import REST, PHOTO, checksum

CHANNELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz']
WIDTH = 2 * FS
KEY = ["subject", "start_sample", "end_sample", "nominal_hz"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def locate(x, template):
    n = len(template)
    sums = np.r_[0., np.cumsum(x*x)]
    errors = sums[n:]-sums[:-n]-2*signal.correlate(x,template,mode='valid',method='fft')+np.sum(template*template)
    return int(np.argmin(errors))


def overlap_search(a, b, fs=500):
    candidates = set()
    for ch in [0,8]:
        for n in [50,500,2000]:
            candidates.add(locate(a[ch], b[ch,:n]))
        for offset in [7500, b.shape[1]//2, max(0,b.shape[1]-2000)]:
            if offset+50 <= b.shape[1]:
                candidates.add(locate(a[ch], b[ch,offset:offset+500])-offset)
        candidates.add(-locate(b[ch], a[ch,:500]))
    results = []
    for lag in sorted(candidates):
        ai, bi = max(lag,0),max(-lag,0)
        n = min(a.shape[1]-ai,b.shape[1]-bi)
        if n < 50:
            continue
        x,y = a[:,ai:ai+n],b[:,bi:bi+n]
        differences = np.max(np.abs(x-y),axis=1)
        exact = int(np.sum(differences == 0))
        near = int(np.sum(differences <= 1e-9))
        informative = int(np.sum(np.std(x,axis=1)>1e-6)) >= 10
        label = ('exact' if exact == 19 else 'numerical_precision' if near == 19
                 else '18_channels_match' if near >= 18 else 'candidate_only')
        if not informative:
            label = 'uninformative_flat_match'
        results.append(dict(lag_samples=lag,closed_start_seconds=ai/fs,photo_start_seconds=bi/fs,
            overlap_seconds=n/fs,photo_end_seconds=(bi+n)/fs,closed_end_seconds=(ai+n)/fs,
            exact_channels=exact,matching_channels_1nv=near,max_difference_v=float(differences.max()),
            rms_difference_v=float(np.sqrt(np.mean((x-y)**2))),
            differing_channels='|'.join(CHANNELS[i] for i in np.flatnonzero(differences>1e-9)),
            informative=informative,classification=label))
    confirmed = [r for r in results if r['classification'] in ['exact','numerical_precision','18_channels_match']]
    best = max(confirmed,key=lambda r:r['overlap_seconds']) if confirmed else min(results,key=lambda r:r['rms_difference_v'])
    return best,results

def flags_for(record, raw, volts):
    rows = []
    def flag(a, b, kind):
        rows.append(dict(subject=record["subject"], dataset=record["dataset"], source="raw",
                         start_sample=int(a), end_sample=int(b), kind=kind))
    for a, b in runs(np.all(volts == 0, axis=0)):
        flag(a, b, "all_channel_zero")
    for a, b in runs(np.max(np.abs(np.diff(volts, axis=1)), axis=0) > 500e-6):
        flag(a, b+1, "step_over_500uv")
    for channel in volts:
        for a, b in runs(np.diff(channel) == 0):
            if b-a >= FS//10-1 and channel[a] != 0:
                flag(a, b+1, "nonzero_plateau_100ms")
    for event in raw.annotations:
        label = event["description"].lower()
        if "boundary" in label or label.startswith(("bad", "edge")):
            flag(round(event["onset"]*FS), round((event["onset"]+event["duration"])*FS),
                 "annotation_boundary_or_bad")
    return pd.DataFrame(rows, columns=["subject","dataset","source","start_sample","end_sample","kind"])


def read_pair(root, sid, diagnosis, hashes):
    pair = []
    for ds in [REST, PHOTO]:
        path, = (root / ds / sid / "eeg").glob("*_eeg.set")
        external = isinstance(loadmat(path, simplify_cells=True, variable_names=["data"])["data"], str)
        files = [path, path.with_suffix(".fdt")] if external else [path]
        if ds == PHOTO:
            files.append(path.with_name(path.name.replace("_eeg.set","_events.tsv")))
        for f in files:
            hashes[f.relative_to(root).as_posix()] = checksum(f)
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
        volts = raw.get_data()
        check(raw.ch_names == CHANNELS and raw.info["sfreq"] == FS and np.isfinite(volts).all(),
              "Unexpected channels, sampling rate or nonfinite EEG")
        rec = dict(dataset=ds, subject=sid, source="raw", diagnosis=diagnosis,
                   path=path.relative_to(root).as_posix(), n_samples=raw.n_times,
                   sampling_hz=FS, external_data=external)
        # Preserve the EEGLAB sample precision used by the training cache.
        x = (np.fromfile(path.with_suffix(".fdt"), dtype="<f4").reshape(19, -1, order="F")
             if external else loadmat(path, variable_names=["data"])["data"])
        check(x.shape == volts.shape and np.allclose(x*1e-6, volts, atol=1e-11), "EEG loader disagreement")
        pair.append((rec, path, volts, x, flags_for(rec, raw, volts)))
    return pair


def select_windows(pair, ov):
    ranges = dict(ov)
    if ov["classification"] == "candidate_only":
        for prefix in ("closed", "photo"):
            ranges[prefix+"_end_seconds"] = ranges[prefix+"_start_seconds"]
    rest, photo, packed = [], [], []
    for rec, path, _, x, flags in reversed(pair):
        photic = rec["dataset"] == PHOTO
        if not photic and not photo:
            continue
        _, _, _, y = prepare_signal(x, ranges, flags, photic)
        if photic:
            events, blocks, _ = condition_intervals(path, x.shape[1])
            clinical = np.zeros(x.shape[1], bool)
            marks = events.loc[events.label.str.contains("movement|swallow|cough|speech"), "index"]
            clinical[marks[marks.between(0, len(clinical)-1)]] = True
            for block in blocks:
                a, b = block["start_sample"], block["end_sample"]
                if (block["eye_state"] != "open eyes" or b-a < WIDTH
                        or block["hz"] not in (5, 10, 15, 20)):
                    continue
                valid = clear(clinical[a:b] | ~np.isfinite(y[0,a:b]), WIDTH) & qc(y[:,a:b], WIDTH)
                hz = block["hz"]
                photo.extend((rec["subject"], i+a, i+a+WIDTH, hz)
                             for i in np.flatnonzero(valid[::WIDTH])*WIDTH)
                starts = np.flatnonzero(valid)
                j = 0
                while j < len(starts):
                    i = starts[j]
                    packed.append((rec["subject"], i+a, i+a+WIDTH, hz))
                    j = starts.searchsorted(i+WIDTH)
        else:
            for a in range(0, y.shape[1]-WIDTH+1, WIDTH):
                z = y[:, a:a+WIDTH]
                if np.isfinite(z).all():
                    p, q = np.ptp(z, axis=1), np.ptp(z-z.mean(axis=0), axis=1)
                    if min(p.min(), q.min()) >= .5 and max(p.max(), q.max()) <= 200:
                        rest.append((rec["subject"], a, a+WIDTH, 0))
    return rest, photo, packed


def allocate(w):
    people = w[["subject","diagnosis"]].drop_duplicates().sort_values("subject").reset_index(drop=True)
    check(people.subject.is_unique and len(people)==73, "Unexpected paired roster")
    photo = w[w.dataset=="ds006036"]
    freq = pd.crosstab(photo.subject, photo.nominal_hz).reindex(people.subject)
    check(freq.columns.tolist()==[5,10,15,20] and freq.notna().all().all(), "Unexpected frequency coverage")
    counts = freq.to_numpy()
    groups = list(people.groupby("diagnosis").indices.values())
    rng = np.random.default_rng(42)
    best = None
    for _ in range(5000):
        assignment = np.zeros(len(people),int)
        offset = 0
        cells = []
        for ids in groups:
            slots = (np.arange(len(ids))+offset)%5
            assignment[rng.permutation(ids)] = slots
            offset += len(ids)
            cells.append(np.stack([counts[ids[assignment[ids]==k]].sum(axis=0) for k in range(5)]))
        cells = np.array(cells)
        score = ((cells==0).sum(), np.var(cells.sum(axis=(0,2))), np.var(cells,axis=1).sum())
        if best is None or score < best:
            best, folds = score, assignment.copy()
    people["test_fold"] = folds+1
    return people


def build(root, out):
    check(not out.exists(), "Destination already exists. Choose a new, empty output path.")
    labels = []
    hashes = {}
    for ds in [REST, PHOTO]:
        tsv = root / ds / "participants.tsv"
        hashes[tsv.relative_to(root).as_posix()] = checksum(tsv)
        table = pd.read_csv(tsv, sep="\t", usecols=["participant_id","Group"])
        labels.append(table.set_index("participant_id").Group.map({"A":"AD","F":"FTD","C":"HC"}).sort_index())
    people = labels[0]
    check(people.equals(labels[1]) and len(people)==88 and people.index.is_unique
          and people.index.str.fullmatch(r"sub-\d{3}").all() and people.notna().all(), "Roster mismatch")
    records, flags, overlaps, rest, photo, packed = [], [], [], [], [], []
    for count, (sid, dx) in enumerate(people.items(), 1):
        pair = read_pair(root, sid, dx, hashes)
        for rec, _, _, _, f in pair:
            records.append(rec)
            flags.append(f)
        ov, _ = overlap_search(pair[0][2], pair[1][2])
        overlaps.append(dict(subject=sid, **ov))
        # Quarantine a photic file containing the complete resting trace.
        if ov["classification"] != "candidate_only" and round(ov["overlap_seconds"]*FS)==pair[0][2].shape[1]:
            continue
        r, p, q = select_windows(pair, ov)
        rest.extend(r)
        photo.extend(p)
        packed.extend(q)
        if count % 10 == 0 or count == 88:
            print(f"Checked {count}/88 recording pairs", flush=True)
    overlaps = pd.DataFrame(overlaps)
    check(overlaps.classification.value_counts().to_dict()==dict(exact=68, numerical_precision=3,
          candidate_only=13, **{"18_channels_match":4}), "Shared-span audit mismatch")
    counts = len(rest), len(photo), len(packed)
    check(counts == (24829,221,262), f"Unexpected resting, grid and packed window counts {counts}")
    windows = pd.concat([pd.DataFrame(rows, columns=KEY).assign(dataset=ds)
                         for rows, ds in [(rest,REST),(photo,PHOTO)]],ignore_index=True)
    windows["diagnosis"] = windows.subject.map(people)
    roster = allocate(windows)
    tables = {"recordings":pd.DataFrame(records), "overlaps":overlaps, "suspect_intervals":pd.concat(flags),
              "participant_folds":roster, "paired_windows":windows,
              "input_integrity":pd.DataFrame(sorted(hashes.items()), columns=["path","sha256_after"])}
    packed = pd.DataFrame(packed, columns=KEY)
    check(len(packed[packed.subject.isin(roster.subject)])==255, "Unexpected packed window count")
    for name, digest in hashes.items():
        check(checksum(root / name)==digest, "Input changed during processing")
    out.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(out / (name+".csv"),index=False)
    packed.to_csv(out / "packed_candidates.csv",index=False)
    print("Local manifests ready for 73 paired participants.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data")
    parser.add_argument("--output", type=Path, default=ROOT/"baseline_inputs")
    args = parser.parse_args()
    build(args.data_root.resolve(), args.output.resolve())
