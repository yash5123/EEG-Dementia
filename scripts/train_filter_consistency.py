"""Participant-disjoint matched filtering experiments for the original two-second EMG benchmark."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

import train_masked_emg as m
from train_masked_emg import ROOT, TABLES, REST, PHOTO, CHANNELS, audit, check, tests, clean_window, emg
from audit_photic_recovery import overlap_for
from eeg_signal import prepare_signal

OUT = emg.OUTPUTS / "filter_consistency"
PREVIOUS = ROOT / "results/masked_emg/20261214T075415105024Z_full"
REF = PREVIOUS / "participant_predictions.csv"
PINS = {
    PREVIOUS / "photic_windows.csv": "1fb3e0b53a912f76f819aba3b35bd8d5f37611af0719abff77e38d6be0a8ecfe",
    REF: "679162b3356e64acaf05c86365ea4526f089f4ea9bb43fe922800a07b53e9095",
    PREVIOUS / "run.json": "fa26d60cc4d3c7abc1573fc6465d934a443f2d6c53bf2b488772f92274a8c1f1",
}
HISTORY = {"A": "scratch", "B": "rest", "C": "mixed"}
COORDINATES = {
    "common_rest": "f25f913ef1a59f8e0bc18783aa244b4f45d677b8f24386ade09d7ce1b04e39ca",
    "fir_mixed": "fe7ef0ca8dc836b42f2ec1799cdda9e59fbfe9f7e200baa72629250a3ddea985",
}
# Each entry specifies initialization, pretraining cache and downstream cache.
PLAN = {
    "B_common": ("rest", "fir_context", "iir"),
    "D": ("rest", "iir_rest", "iir"),
    "E": ("scratch", None, "fir"),
    "F": ("mixed", "fir_mixed", "fir"),
}
PAIRS = [("D", "B_common"), ("F", "E"), ("D", "A"), ("D", "B"), ("E", "A"), ("F", "C"), ("B_common", "B")]


def reflected(x):
    check(x.shape == (19, 1000), "Expected a complete two-second interval")
    return clean_window(np.pad(x, ((0, 0), (audit.PAD, audit.PAD)), mode="reflect"))


def make_caches(dataset, tmp, stack):
    rows, rest, photo, matched, pre = dataset
    inventory = (
        pd.read_csv(TABLES / "recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    )
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")
    maps = {}
    for name, n in [
        ("iir", len(rows)),
        ("fir", len(rows)),
        ("fir_context", len(pre)),
        ("iir_rest", len(pre)),
        ("fir_mixed", len(pre)),
    ]:
        maps[name] = np.memmap(tmp / (name + ".bin"), mode="w+", dtype="float32", shape=(n, 19, 1000))
        stack.callback(emg.close_memmap, maps[name])
    eligible = np.zeros(len(pre), bool)
    mixed = np.zeros(len(pre), bool)
    log = []
    warnings = []
    for (sid, ds), g in rows.groupby(["subject", "dataset"]):
        path, x, names = audit.read_signal(inventory.loc[sid, ds])
        check(names == CHANNELS and sid != audit.BLOCKED, "Invalid participant or montage")
        suspect = flags[(flags.subject == sid) & (flags.dataset == ds)]
        ov = overlaps.loc[sid]
        shared, _, bad, signal = prepare_signal(x, overlap_for(ov), suspect, ds == PHOTO)
        if ds == PHOTO:
            events, blocks = audit.intervals(path, x.shape[1], sid)
            marks = audit.event_mask(events, x.shape[1], "movement|swallow|cough|speech", 0)
        for r in g.itertuples():
            a, b = r.start_sample, r.end_sample
            y = signal[:, a:b]
            check(
                y.shape == (19, 1000) and np.isfinite(y).all() and not (bad[a:b] | shared[a:b]).any(),
                sid + " unsafe downstream window",
            )
            if ds == PHOTO:
                check(
                    not marks[a:b].any()
                    and any(
                        z["start_sample"] <= a
                        and b <= z["end_sample"]
                        and z["eye_state"] == "open eyes"
                        and z["hz"] == r.nominal_hz
                        for z in blocks
                    ),
                    sid + " photic timing",
                )
            z = reflected(x[:, a:b])
            check(np.isfinite(z).all(), "Nonfinite FIR input")
            maps["iir"][r.Index] = (y - y.mean(axis=0)) / 20.0
            maps["fir"][r.Index] = (z - z.mean(axis=0)) / 20.0
            if not tests(z)[0]:
                warnings.append(
                    dict(
                        subject=sid,
                        dataset=ds,
                        start_sample=a,
                        matched=r.Index in matched.index,
                        packed=r.Index in photo.index,
                        filtered_max=np.ptp(z, axis=1).max(),
                        car_max=np.ptp(z - z.mean(axis=0), axis=1).max(),
                    )
                )
        # Re-evaluate the stricter overlap, event and signal guards used only for the SSL manifest.
        prefix = "closed" if ds == REST else "photo"
        a, b = [round(ov[prefix + "_" + edge + "_seconds"] * audit.FS) for edge in ("start", "end")]
        reject = audit.artifact_mask(x, suspect)
        reject[max(0, a - audit.GUARD) : b + audit.GUARD] = True
        if ds == PHOTO:
            outside, marked, edges, _ = audit.protocol(path, x.shape[1], sid)
            reject |= outside | marked
        else:
            edges = [0, x.shape[1]]
        last = 0
        sub = pre[(pre.subject == sid) & (pre.dataset == ds)]
        for r in sub.itertuples():
            s = r.support_start
            t = s + audit.SPAN
            check(
                last <= s
                and t <= x.shape[1]
                and not reject[s:t].any()
                and t <= edges[np.searchsorted(edges, s, side="right")],
                sid + " SSL support",
            )
            last = t
            raw = x[:, s:t]
            a, b = s + audit.PAD, t - audit.PAD
            context = clean_window(raw)
            check(np.ptp(raw, axis=1).max() <= 500 and tests(context)[0], "Original pretraining QC")
            v = reflected(x[:, a:b])
            if tests(v)[0]:
                mixed[r.Index] = True
                maps["fir_mixed"][r.Index] = v / 20.0
            if ds == REST:
                z = signal[:, a:b]
                if np.isfinite(z).all() and tests(z)[0]:
                    eligible[r.Index] = True
                    maps["fir_context"][r.Index] = context / 20.0
                    maps["iir_rest"][r.Index] = z / 20.0
        log.append(
            dict(
                subject=sid,
                dataset=ds,
                original=len(sub),
                common_rest=int(eligible[sub.index].sum()),
                fir_mixed=int(mixed[sub.index].sum()),
            )
        )
    for cache in maps.values():
        cache.flush()
    counts = pd.DataFrame(log)
    qc = pd.DataFrame(
        warnings,
        columns=["subject", "dataset", "start_sample", "matched", "packed", "filtered_max", "car_max"],
    )
    print(counts.groupby("dataset")[["original", "common_rest", "fir_mixed"]].sum().to_string(), flush=True)
    print(
        "FIR downstream QC flags",
        len(qc),
        "matched",
        qc.matched.sum(),
        "packed",
        qc.packed.sum(),
        flush=True,
    )
    return maps, pre.loc[eligible], pre.loc[mixed], counts, qc


def references():
    previous = pd.read_csv(REF)
    return {key: previous[previous.arm == arm] for key, arm in HISTORY.items()}


def sensitivity(out, photo, qc, folds, smoke):
    """Re-pool the same held-out window probabilities after the additional FIR range check."""
    keys = m.ORDER + ["nominal_hz", "start_sample", "end_sample"]
    expected = photo[photo.test_fold.isin(folds)][keys].sort_values(keys).reset_index(drop=True)
    exclude = qc[qc.packed][["subject", "start_sample"]]
    frames = dict(tuple(pd.read_csv(out / "photic_windows.csv").groupby("arm")))
    if not smoke:
        old = pd.read_csv(PREVIOUS / "photic_windows.csv")
        frames.update({key: old[old.arm == name] for key, name in HISTORY.items()})
    reports = []
    predictions = []
    for name, w in frames.items():
        pd.testing.assert_frame_equal(
            w[keys].sort_values(keys).reset_index(drop=True), expected, check_dtype=False
        )
        flagged = w.merge(exclude, how="left", indicator=True, validate="one_to_one")
        passing = flagged[flagged._merge == "left_only"]
        for cond in (m.PRIMARY, "photic"):
            g = emg.aggregate_windows(passing, equal_rate=cond == m.PRIMARY)
            check(set(g.diagnosis) == set(m.C), "Missing class in sensitivity analysis")
            predictions.append(g.assign(arm=name, condition=cond))
            r = emg.recalls(g)
            reports.append(
                dict(
                    arm=name,
                    condition=cond,
                    participants=len(g),
                    windows=len(passing),
                    balanced_accuracy=r.mean(),
                    **{"recall_" + c: r[c] for c in m.C},
                )
            )
    pd.concat(predictions).to_csv(out / "fir_pass_predictions.csv", index=False)
    pd.DataFrame(reports).to_csv(out / "fir_pass_metrics.csv", index=False)
    print(f"FIR sensitivity only: {len(passing)} windows in {len(g)} participants.", flush=True)


def run(args, device, dataset, maps, common, mixed, counts, qc, hashes):
    pools = {"common_rest": common, "fir_mixed": mixed}
    coords = {
        k: m.sha256(v.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        for k, v in pools.items()
    }
    check(coords == COORDINATES, "Pretraining coordinates differ from local verification")
    variants = {}
    splits = []
    for arm, (strategy, _, _) in PLAN.items():
        variants[arm] = (*dataset[:4], common if strategy == "rest" else mixed)
        splits.append(m.split_log(variants[arm], strategy=strategy).assign(arm=arm))
    check(
        len(qc[qc.packed]) == 56 and len(qc[qc.matched]) == 18 and len(qc) == 2511,
        "FIR quality flags changed",
    )
    print("Verified 292 files, 73 participants, 20 inner splits and 5 outer refits per arm.", flush=True)
    if args.verify_data:
        return
    protocol = m.run_protocol(
        args,
        device,
        hashes,
        tuple(PLAN),
        "D_minus_B_common and F_minus_E on photic_equal_rate",
        {**m.PINS, **PINS},
    )
    protocol.update(
        arms_config={
            k: dict(initialization=s, pretraining=p, downstream=d) for k, (s, p, d) in PLAN.items()
        },
        comparisons=PAIRS,
        historical=HISTORY,
        coordinate_sha256=coords,
        downstream="Original 24829 rest, 221 matched and 255 packed photic. Frozen original eligibility.",
        iir="Butterworth 0.5-45 Hz order 4, forward-backward on continuous usable spans, 3500-sample guards",
        fir="201 taps, 40 Hz, linear detrend. B_common uses real context. E and F reflect 100 samples inside each edge.",
        pretraining_qc="Original supports plus 0.5-200 uV range before and after CAR on the alternative transform",
        fir_sensitivity="Re-pool held-out photic windows passing FIR range QC. Exclude participants with none. No refitting.",
        fir_flags=int(len(qc)),
        fir_packed_flags=int(qc.packed.sum()),
    )
    out, meta, signature = m.start_run(args, protocol, OUT)
    pd.concat(splits).to_csv(out / "split_audit.csv", index=False)
    dataset[3].to_csv(out / "matched_windows.csv", index=False)
    for name, pool in pools.items():
        pool.to_csv(out / (name + ".csv"), index=False, lineterminator="\n")
    counts.to_csv(out / "pretraining_counts.csv", index=False)
    qc.to_csv(out / "fir_range_flags.csv", index=False)
    for outer in protocol["folds"]:
        for arm, (strategy, ssl, signal) in PLAN.items():
            m.train_fold(
                variants[arm],
                maps[signal],
                maps.get(ssl),
                arm,
                outer,
                device,
                args.smoke,
                out,
                signature,
                strategy=strategy,
            )
    m.summarize(
        out,
        dataset,
        protocol["folds"],
        args.smoke,
        arms=tuple(PLAN),
        scratch="E",
        references=references(),
        pairs=PAIRS,
    )
    sensitivity(out, dataset[2], qc, protocol["folds"], args.smoke)
    m.finish_run(out, meta)


def main():
    args, device = m.parse_args(__doc__)
    for p, h in PINS.items():
        check(m.digest(p) == h, "Changed reference " + str(p))
    dataset = m.data()
    hashes = m.verify_files(dataset[0])
    archived = json.loads((PREVIOUS / "run.json").read_text())
    check(archived["status"] == "complete" and archived["raw_sha256"] == hashes, "Reference inputs changed")
    OUT.mkdir(exist_ok=True, parents=True)
    print("Preparing matched EEG inputs. Temporary storage required is about 8.5 GB.", flush=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp, ExitStack() as stack:
        run(args, device, dataset, *make_caches(dataset, Path(tmp), stack), hashes)


if __name__ == "__main__":
    main()
