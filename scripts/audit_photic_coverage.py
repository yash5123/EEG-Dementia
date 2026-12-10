"""Reproduce canonical open-eye windows and audit recoverable non-overlapping time."""
from local_cohort import cohort_rules
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from eeg_signal import FS, GUARD, ROOT, prepare_signal, read_signal

def condition_intervals(path, n, *, start_sample=0):
    events = pd.read_csv(path.with_name(path.name.replace("_eeg.set", "_events.tsv")), sep="\t", keep_default_na=False)
    events["label"] = events.trial_type.str.strip().str.lower()
    events["index"] = np.ceil(events.onset * FS - 1e-8).astype(int)
    protocol = events.loc[events["index"] >= start_sample]
    photo = protocol[protocol.label.str.fullmatch(r"photo\s+\d+\s*hz")]
    pulses = events.loc[events.label.eq("photo/hv mark"), "index"].to_numpy()
    eyes = protocol[protocol.label.isin(["open eyes", "closed eyes"])]
    reset = protocol.loc[protocol.label.str.contains("cal|reset"), "index"].min()
    stop = n if pd.isna(reset) else int(reset)
    condition = np.full(n, -1, dtype=int)
    intervals = []
    for (_, onset), end in zip(photo.iterrows(), [*photo["index"].iloc[1:], n]):
        hz = int(re.search(r"\d+", onset.label).group())
        pts = pulses[(pulses >= onset["index"]) & (pulses < min(end, stop))]
        for train in np.split(pts, np.flatnonzero(np.diff(pts) > 1.5 * FS / hz) + 1):
            if len(train) < 3 or abs(FS / np.median(np.diff(train)) / hz - 1) > .1:
                continue
            start, last = int(train[0]), int(train[-1]) + 1
            cuts = sorted({start, last, *eyes.loc[eyes["index"].between(start, last), "index"]})
            for a, b in zip(cuts, cuts[1:]):
                preceding = eyes[eyes["index"] <= a]
                state = preceding.label.iloc[-1] if len(preceding) else "unknown"
                condition[a:b] = len(intervals)
                intervals.append(dict(start_sample=a, end_sample=b, eye_state=state, hz=hz,
                                      train_start=int(train[0]), train_last=int(train[-1]), train_pulses=len(train)))
    return events, intervals, condition


def clear(mask, length):
    counts = np.r_[0, np.cumsum(mask)]
    return counts[length:] == counts[:-length]


def qc(y, length):
    """Rolling peak-to-peak for all complete placements. Finite interiors are checked separately."""
    safe = np.nan_to_num(y)
    passed = np.ones(y.shape[1]-length+1, bool)
    for ref in [safe, safe-safe.mean(axis=0)]:
        maxima = maximum_filter1d(ref, length, axis=1)
        minima = minimum_filter1d(ref, length, axis=1)
        p = (maxima-minima)[:,length//2:length//2+len(passed)]
        passed &= ((p >= .5) & (p <= 200)).all(axis=0)
    return passed




def covered_samples(valid, width):
    starts = np.flatnonzero(valid)
    return int(width + np.minimum(np.diff(starts), width).sum()) if starts.size else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guard", type=int, default=GUARD, help="Edge guard samples for segmented bandpass filtering.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "photic_coverage")
    parser.add_argument("--prefix", default="", help="Optional filename prefix for non-default guard audits.")
    args = parser.parse_args()
    tables = ROOT / "baseline_inputs"
    recs = pd.read_csv(tables / "recordings.csv").query("source=='raw' and dataset=='ds006036'")
    overlap = pd.read_csv(tables / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(tables / "suspect_intervals.csv").query("source=='raw' and dataset=='ds006036'")
    expected = pd.read_csv(tables / "paired_windows.csv").query("dataset=='ds006036'")
    width = 2 * FS
    blocks, canonical, candidates = [], [], []
    for rec in recs.itertuples():
        path, x, _ = read_signal(rec)
        ov = overlap.loc[rec.subject].copy()
        if ov.classification == "candidate_only":
            ov.photo_end_seconds = ov.photo_start_seconds
        shared, _, bad, y = prepare_signal(x, ov, flags[flags.subject.eq(rec.subject)], True, guard=args.guard)
        events, intervals, _ = condition_intervals(path, x.shape[1])
        clinical = np.zeros(x.shape[1], bool)
        marks = events.loc[events.label.str.contains("movement|swallow|cough|speech"), "index"]
        clinical[marks[marks.between(0, len(clinical)-1)]] = True
        for block in intervals:
            a, b = block["start_sample"], block["end_sample"]
            stages = {}
            eligible = (block["eye_state"] == "open eyes" and block["hz"] in (5, 10, 15, 20)
                        and rec.subject != cohort_rules()["quarantine"])
            valid = np.ones(max(0, b-a-width+1) if eligible else 0, bool)
            covered = covered_samples(valid, width)
            stages["short_interval_seconds"] = (b-a-covered)/FS if eligible else 0
            for name, reject in (("shared", shared[a:b]), ("artifact", bad[a:b]),
                                 ("guard", ~np.isfinite(y[0,a:b])), ("clinical", clinical[a:b])):
                before = valid.sum()
                if valid.size:
                    valid &= clear(reject, width)
                stages[name + "_lost_starts"] = before - valid.sum()
                remaining = covered_samples(valid, width)
                stages[name + "_lost_seconds"] = (covered - remaining)/FS
                covered = remaining
            before = valid.sum()
            if valid.size:
                valid &= qc(y[:,a:b], width)
            stages["amplitude_lost_starts"] = before - valid.sum()
            remaining = covered_samples(valid, width)
            stages["amplitude_lost_seconds"] = (covered - remaining)/FS
            grid = np.flatnonzero(valid[::width]) * width
            canonical.extend((rec.subject, a+i, a+i+width, block["hz"]) for i in grid)
            starts = np.flatnonzero(valid)
            packed = []
            j = 0
            while j < len(starts):
                offset = starts[j]
                packed.append(offset)
                j = starts.searchsorted(offset + width)
            candidates.extend((rec.subject, a+i, a+i+width, block["hz"]) for i in packed)
            blocks.append(dict(subject=rec.subject, **block, seconds=(b-a)/FS, eligible=eligible,
                               **stages, grid_placement_lost_seconds=(remaining-len(grid)*width)/FS,
                               passing_starts=len(starts), grid=len(grid), packed=len(packed)))
    cols = ["subject", "start_sample", "end_sample", "nominal_hz"]
    if args.guard == GUARD and sorted(canonical) != sorted(expected[cols].itertuples(index=False, name=None)):
        raise ValueError("Reconstructed canonical windows differ from the frozen manifest")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(blocks)
    detail.to_csv(out / f"{args.prefix}verified_intervals.csv", index=False)
    pd.DataFrame(candidates, columns=cols).to_csv(out / f"{args.prefix}packed_candidates.csv", index=False)
    summary = detail.groupby("subject")[["grid", "packed"]].sum().reindex(recs.subject, fill_value=0)
    summary.to_csv(out / f"{args.prefix}participant_coverage.csv")
    print(summary.agg(["sum", lambda s: s.gt(0).sum()]).rename(index={"<lambda>": "participants"}))
    print(detail.groupby(["eye_state", "eligible"]).seconds.sum())
    print(detail.filter(like="_lost_starts").sum())


if __name__ == "__main__":
    main()
