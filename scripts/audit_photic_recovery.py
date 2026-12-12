"""Outcome-free photic recovery audit. All output windows use zero-based half-open bounds."""

from local_cohort import cohort_rules
import json

import numpy as np
import pandas as pd
from scipy.signal import firwin, freqz, periodogram

from audit_photic_coverage import condition_intervals, clear, qc
from eeg_signal import FS, GUARD, ROOT, prepare_signal, read_signal
from train_bandpower_baseline import PHOTO, REST, TABLES, verify_raw, checksum

OUT = ROOT / "supporting_materials" / "outputs" / "photic_recovery"
PACKED = ROOT / "results" / "photic_coverage" / "packed_candidates.csv"
KEYS = ["subject", "start_sample", "end_sample", "nominal_hz"]
RATES = (5, 10, 15, 20)
PAD = 100
TAPS = firwin(2 * PAD + 1, 40, fs=FS, window=("kaiser", 7.5))
PRIMARY = "local_2s"
LOCAL = {PRIMARY: 1000, "local_1.6s": 800, "local_1.5s": 750, "local_1.2s": 600, "local_1s": 500}
NOTES = "movement|swallow|cough|speech|muscle|tinagma|cal|reset"
CHANNELS = [
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "Fz",
    "Cz",
    "Pz",
]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def pack(starts, step):
    out = []
    for s in starts:
        if not out or s >= out[-1] + step:
            out.append(int(s))
    return out


def clean_window(samples):
    # Valid FIR convolution uses exactly 100 context samples on each side.
    z = np.array([np.convolve(c, TAPS, "valid") for c in samples])
    t = np.linspace(-1.0, 1.0, z.shape[1])
    z -= z.mean(1, keepdims=True)
    z -= ((z * t).sum(1) / (t @ t))[:, None] * t
    return z


def tests(x):
    p = np.ptp(x, axis=1)
    q = np.ptp(x - x.mean(0), axis=1)
    return (
        min(p.min(), q.min()) >= 0.5 and p.max() <= 200 and q.max() <= 200,
        q.min() >= 0.5 and q.max() <= 200,
    )


def measure(x, hz):
    car = x - x.mean(axis=0)
    f, psd = periodogram(car, fs=FS, window="hann", axis=1, nfft=2 * FS)
    occ = psd[[8, 9]].mean(0)

    def snr(rate):
        idx = np.argmin(abs(f - rate))
        return 10 * np.log10(max(occ[idx], 1e-20) / max(occ[idx + np.array([-6, -4, 4, 6])].mean(), 1e-20))

    bands = (abs(f - hz) > 1.5) & (abs(f - 2 * hz) > 1.5)
    lat = psd[10:16]
    hf = lat[:, bands & (f >= 20) & (f <= 35)].sum(1)
    lf = lat[:, bands & (f >= 4) & (f <= 15)].sum(1)
    return dict(
        fp_ptp=np.ptp(car[:2], axis=1).max(),
        emg_ratio=(hf / np.maximum(lf, 1e-15)).max(),
        snr=snr(hz),
        snr10=snr(10),
        snr15=snr(15),
        power_line=psd[:, (f >= 49) & (f <= 51)].sum() / max(psd[:, (f >= 1) & (f <= 35)].sum(), 1e-15),
        delta=psd[:, (f >= 0.5) & (f < 4)].sum() * (f[1] - f[0]) / 19,
    )


def overlap_for(row):
    adj = row.copy()
    if adj.classification == "candidate_only":
        for prefix in ("closed", "photo"):
            adj[prefix + "_end_seconds"] = adj[prefix + "_start_seconds"]
    return adj


def intervals(path, n, sid):
    events, blocks, _ = condition_intervals(path, n)
    if sid == cohort_rules()["post_reset"]:
        check(events.loc[events.label.str.contains("reset"), "index"].min() == 1042, "RESET changed")
        _, blocks, _ = condition_intervals(path, n, start_sample=1043)
    eyes = events[events.label.isin(["open eyes", "closed eyes"])]
    for block in blocks:
        a = block["start_sample"]
        block["explicit"] = bool(((eyes["index"] == a) & (eyes.label == block["eye_state"])).any())
    return events, blocks


def event_mask(events, n, pattern, margin):
    bad = np.zeros(n, bool)
    for s in events.loc[events.label.str.contains(pattern), "index"]:
        bad[max(0, s - margin) : min(n, s + margin + 1)] = True
    return bad


def legacy_pass(filtered, reject, a, b):
    if b - a < 1000:
        return np.array([], dtype=int)
    ok = clear(reject[a:b] | ~np.isfinite(filtered[0, a:b]), 1000)
    ok &= qc(filtered[:, a:b], 1000)
    return np.flatnonzero(ok) + a


def local_starts(x, reject, a, b, width):
    # Test a 20 ms grid plus the last feasible position. Use only local support.
    span = width + 2 * PAD
    if b - a < span:
        return [], []
    ok = clear(reject[a:b], span)
    starts = np.unique(np.r_[np.arange(0, len(ok), 10), len(ok) - 1])
    starts = starts[ok[starts]]
    if not len(starts):
        return [], []
    filtered = np.array([np.convolve(c[a:b], TAPS, "valid") for c in x])
    t = np.linspace(-1.0, 1.0, width)
    both, car = [], []
    for offset in starts:
        s = a + int(offset)
        y = filtered[:, offset : offset + width]
        y = y - ((y * t).sum(1) / (t @ t))[:, None] * t
        dual, referenced = tests(y)
        if dual:
            both.append(s + PAD)
        if referenced and np.ptp(x[:, s : s + span], axis=1).max() <= 500:
            car.append(s + PAD)
    return both, car


def scan_photo(rec, ov, flags, records, baseline, blocks_log):
    sid = rec.subject
    path, x, labels = read_signal(rec)
    check(labels == CHANNELS, sid + " montage")
    shared, _, bad, filtered = prepare_signal(x, overlap_for(ov), flags, True)
    events, blocks = intervals(path, x.shape[1], sid)
    old_marks = event_mask(events, x.shape[1], "movement|swallow|cough|speech", 0)
    clinical = event_mask(events, x.shape[1], NOTES, FS // 2)
    reject = bad | shared | clinical | (np.abs(x).max(axis=0) >= 6300)
    if sid == cohort_rules()["quarantine"]:
        check(not blocks, "Unexpected stimulation in quarantine")
        return
    pulses = events.loc[events.label.eq("photo/hv mark"), "index"].to_numpy()
    for block in blocks:
        a, b, hz = block["start_sample"], block["end_sample"], block["hz"]
        open_eye = block["eye_state"] == "open eyes"
        common = hz in RATES
        info = dict(
            subject=sid,
            **block,
            seconds=(b - a) / FS,
            shared_seconds=shared[a:b].sum() / FS,
            artifact_seconds=bad[a:b].sum() / FS,
            clinical_seconds=clinical[a:b].sum() / FS
        )
        blocks_log.append(info)
        if not open_eye and block["eye_state"] != "closed eyes":
            continue
        if open_eye and common and sid != cohort_rules()["post_reset"]:
            starts = legacy_pass(filtered, shared | bad | old_marks, a, b)
            for s in pack(starts, 1000):
                baseline.append((sid, s, s + 1000, hz))
            info["canonical"] = len(starts[(starts - a) % 1000 == 0])
            info["grid_starts"] = ",".join(map(str, starts[(starts - a) % 1000 == 0]))
            info["legacy_count"] = len(pack(starts, 1000))
            for s in pack(starts, 1000):
                y = filtered[:, s : s + 1000]
                records.append(
                    dict(
                        method="legacy",
                        subject=sid,
                        start_sample=s,
                        end_sample=s + 1000,
                        nominal_hz=hz,
                        interval_start=a,
                        interval_end=b,
                        **measure(y, hz)
                    )
                )
        if not common or not block["explicit"]:
            continue
        train = pulses[(pulses >= block["train_start"]) & (pulses <= block["train_last"])]
        check(
            len(train) >= 3
            and np.all(np.diff(train) > 0)
            and np.diff(train).max() <= 1.5 * FS / hz
            and abs(FS / np.median(np.diff(train)) / hz - 1) <= 0.1,
            sid + " pulse check",
        )
        for method, width in LOCAL.items():
            if not open_eye and method != PRIMARY:
                continue
            valid, car = local_starts(x, reject, a, b, width)
            methods = {method: (valid, width + 2 * PAD)}
            if not open_eye:
                methods = {"closed_stim_only": (valid, width + 2 * PAD)}
            elif method == "local_1.6s":
                # Intersecting with the CAR check adds the 500 uV full-support limit.
                methods["strict_1.6s"] = (sorted(set(valid).intersection(car)), width + 2 * PAD)
                methods["buffered_1.6s"] = (
                    [s for s in valid if s >= a + 250 and s + width <= b - 250],
                    width + 2 * PAD,
                )
            elif method == PRIMARY:
                methods.update(
                    car_sensitivity=(car, width + 2 * PAD),
                    transition_500ms=(
                        [s for s in valid if s >= a + 250 and s + width <= b - 250],
                        width + 2 * PAD,
                    ),
                    shared_context=(valid, width),
                    half_stride=(valid, width // 2),
                )
            for variant, (choices, step) in methods.items():
                chosen = pack(choices, step)
                info[variant] = len(chosen)
                for s in chosen:
                    end = s + width
                    left, right = s - PAD, end + PAD
                    check(a <= left and right <= b and not reject[left:right].any(), sid + " context")
                    y = clean_window(x[:, left:right])
                    check(tests(y)[int(variant == "car_sensitivity")], sid + " repeat QC")
                    candidate = (
                        ov.classification == "candidate_only"
                        and left < round(ov.photo_end_seconds * FS)
                        and right > round(ov.photo_start_seconds * FS)
                    )
                    records.append(
                        dict(
                            method=variant,
                            subject=sid,
                            start_sample=s,
                            end_sample=end,
                            support_start=left,
                            support_end=right,
                            nominal_hz=hz,
                            interval_start=a,
                            interval_end=b,
                            candidate_intersection=candidate,
                            baseline_guarded=bool(np.isfinite(filtered[:, s:end]).all()),
                            **measure(y, hz)
                        )
                    )


def scan_rest(rec, ov, flags, frozen):
    path, raw, names = read_signal(rec)
    check(names == CHANNELS, rec.subject + " rest montage")
    shared, _, bad, y = prepare_signal(raw, overlap_for(ov), flags, False)
    n = y.shape[1] // 1000
    z = y[:, : n * 1000].reshape(19, n, 1000)
    p = np.ptp(z, axis=2)
    q = np.ptp(z - z.mean(0), axis=2)
    valid = ((p >= 0.5) & (p <= 200) & (q >= 0.5) & (q <= 200)).all(0)
    starts = np.flatnonzero(valid) * 1000
    forbidden = shared | bad
    for s in starts:
        check(
            not forbidden[s - GUARD : s + 1000 + GUARD].any()
            and s >= GUARD
            and s + 1000 + GUARD <= len(shared),
            "rest guard",
        )
    if len(frozen):
        check(np.array_equal(starts, np.sort(frozen.start_sample)), rec.subject + " rest changed")
    return starts


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(TABLES / "recordings.csv").query("source=='raw'")
    expected = pd.read_csv(TABLES / "paired_windows.csv")
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")
    check(len(inv) == 176 and inv.subject.nunique() == 88, "Cohort changed")
    hashes = verify_raw(inv)
    reference = pd.read_csv(TABLES / "input_integrity.csv").set_index("path").sha256_after
    for path in inv[inv.dataset == PHOTO].path:
        event_path = path.replace("_eeg.set", "_events.tsv")
        check(checksum(ROOT / "data" / event_path) == reference.loc[event_path], event_path)
    records, baseline, blocks, rest = [], [], [], []
    for sid, pair in inv.groupby("subject"):
        for rec in pair.itertuples():
            bad = flags[(flags.subject == sid) & (flags.dataset == rec.dataset)]
            if rec.dataset == REST:
                starts = scan_rest(
                    rec,
                    overlaps.loc[sid],
                    bad,
                    expected[(expected.subject == sid) & (expected.dataset == REST)],
                )
                rest.extend((sid, int(s), int(s) + 1000) for s in starts)
            else:
                scan_photo(rec, overlaps.loc[sid], bad, records, baseline, blocks)
        if int(sid[-3:]) % 20 == 0:
            print(sid, flush=True)
    check(
        sorted(baseline) == sorted(pd.read_csv(PACKED)[KEYS].itertuples(index=False, name=None)),
        "Packed mismatch",
    )
    grid = [
        (r["subject"], int(s), int(s) + 1000, r["hz"])
        for r in blocks
        for s in r.get("grid_starts", "").split(",")
        if s
    ]
    check(
        sorted(grid)
        == sorted(expected[expected.dataset == PHOTO][KEYS].itertuples(index=False, name=None)),
        "Grid mismatch",
    )
    pd.DataFrame(records).to_csv(OUT / "placements.csv", index=False)
    pd.DataFrame(blocks).to_csv(OUT / "intervals.csv", index=False)
    pd.DataFrame(rest, columns=KEYS[:3]).to_csv(OUT / "rest_grid.csv", index=False)
    frequencies = np.array([5, 10, 15, 20, 30, 35, 40, 45, 50, 100])
    _, response = freqz(TAPS, worN=frequencies, fs=FS)
    pd.DataFrame(dict(hz=frequencies, gain_db=20 * np.log10(abs(response)))).to_csv(
        OUT / "filter.csv", index=False
    )
    tracked = [
        PACKED,
        *[
            TABLES / name
            for name in (
                "paired_windows.csv",
                "participant_folds.csv",
                "recordings.csv",
                "suspect_intervals.csv",
                "input_integrity.csv",
                "overlaps.csv",
            )
        ],
    ]
    (OUT / "inputs.json").write_text(
        json.dumps({str(p.relative_to(ROOT).as_posix()): checksum(p) for p in tracked}, indent=2)
    )
    print("Reconstructed", len(grid), len(baseline), len(rest), len(hashes), flush=True)


if __name__ == "__main__":
    run()
