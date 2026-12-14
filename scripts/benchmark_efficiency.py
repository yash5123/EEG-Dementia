"""Benchmark archived five-fold classifiers on audited, preprocessed photic EEG."""
import argparse
import io
import json
import multiprocessing
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from evaluate_equal_rate_photic import aggregate_windows
from evaluate_frozen_photic import KEY, manifests
from train_connectivity_cdan import make_connectivity_cdan_model
from train_dann import domain_model
from train_source_cnn import CLASSES, ROOT, build_cache, checksum, make_model, recalls, verify_raw
from train_spectral_cdan import close_memmap, make_dual_model

RUNS = {
    "source_cnn": "source_cnn/20261209T060514287192Z_full",
    "dann": "dann/20261209T061513291164Z_full",
    "spectral_cdan": "spectral_cdan/20261209T073153292662Z_full",
    "connectivity": "connectivity_cdan_extra87/20261209T085226964359Z_full",
    "paired": "spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full",
    "emg": "spectral_paired_distill_matchedval_packed_emg_robust/20261210T110201376464Z_full",
}


def load_models(name, fold, count):
    path = ROOT / "results" / RUNS[name] / f"fold_{fold}.pt"
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if name in ("source_cnn", "dann"):
        bundle = {"seed_0": bundle}
    else:
        assert set(bundle) == {"seed_0", "seed_1", "seed_2"}
    models = []
    for i in range(count):
        if name == "source_cnn":
            model = make_model(torch)
        elif name == "dann":
            model = domain_model(torch)
        elif name == "connectivity":
            model = make_connectivity_cdan_model(torch)
        else:
            mode = "cdan" if name == "spectral_cdan" else "paired_distill"
            model = make_dual_model(torch, mode=mode)
        model.load_state_dict(bundle[f"seed_{i}"], strict=True)
        models.append(model.eval())
    return models


class Operations(TorchDispatchMode):
    """Count dense multiply-accumulates and record real FFTs separately."""
    def __init__(self):
        super().__init__()
        self.macs = 0
        self.transforms = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        op = func._schema.name
        if op == "aten::convolution":
            self.macs += result.numel() * args[1][0].numel()
        elif op in ("aten::mm", "aten::bmm", "aten::mv", "aten::addmm"):
            matrix = args[1] if op == "aten::addmm" else args[0]
            self.macs += result.numel() * matrix.shape[-1]
        elif op in ("aten::_fft_r2c", "aten::_fft_c2r"):
            self.transforms += args[0].shape[0] * args[0].shape[1]
        return result


def infer(models, x):
    probs = [model(x).softmax(dim=1) for model in models]
    return probs[0] if len(models) == 1 else torch.stack(probs).mean(dim=0)


def peak_rss():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


@torch.no_grad()
def profile(name, count, samples, args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rss_start = psutil.Process().memory_info().rss
    models = load_models(name, 1, count)
    full_params = sum(p.numel() for m in models for p in m.parameters() if p.requires_grad)
    for model in models:
        if hasattr(model, "domain"):
            del model.domain
    active = sum(p.numel() for m in models for p in m.parameters())
    checkpoint = io.BytesIO()
    torch.save([m.state_dict() for m in models], checkpoint)
    x = torch.from_numpy(samples)
    counter = Operations()
    # Use decomposed ATen operations for counting, then time normal inference.
    with counter:
        infer(models, x[:1])
    conv_macs = []
    def count_layer(layer, inputs, output):
        conv_macs.append(output.numel() * layer.weight[0].numel())

    hooks = [layer.register_forward_hook(count_layer) for model in models for layer in model.modules()
             if isinstance(layer, (torch.nn.Conv1d, torch.nn.Linear))]
    infer(models, x[:1])
    for hook in hooks:
        hook.remove()
    expected = sum(conv_macs)
    transforms = 0
    if hasattr(models[0], "spectral"):
        extractor = models[0].spectral.extractor
        expected += count * 19 * extractor.band_mat.numel()
        transforms += count * 19
        if hasattr(models[0], "connectivity"):
            expected += count * (19 * extractor.w_slope.numel() + 19 * 19 * 1000)
            transforms += count * 38
    if (counter.macs, counter.transforms) != (expected, transforms):
        raise RuntimeError(f"Operation count mismatch for {name}: {counter.macs}, {counter.transforms} vs {expected}, {transforms}")
    result = dict(model=name, networks=count, cpu_initial_rss_bytes=rss_start, trainable_parameters=full_params,
                  inference_parameters=active, inference_state_bytes=checkpoint.tell(),
                  macs=counter.macs, dense_flops=2 * counter.macs, real_fft_count=counter.transforms)
    timings = measure_latency(models, x, args, result)
    return result, timings


@torch.inference_mode()
def measure_latency(models, x, args, result):
    timings = {}
    for device in args.devices:
        for model in models:
            model.to(device)
        windows = x.split(1)
        for i in range(args.warmup):
            infer(models, windows[i % len(windows)].to(device))
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(args.repeats):
            window = windows[i % len(windows)].to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter_ns()
            pred = infer(models, window)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((perf_counter_ns() - start) / 1e6)
            del pred, window
        timings[device] = times
        result[f"{device}_median_ms"], result[f"{device}_p95_ms"] = np.percentile(times, [50, 95])
        if device == "cpu":
            result["cpu_peak_process_bytes"] = peak_rss()
        else:
            result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    return timings


@torch.inference_mode()
def evaluate(name, data, cache, channels):
    directory = ROOT / "results" / RUNS[name]
    record = json.loads((directory / "run.json").read_text())
    if record["channels"] != channels or record["classes"] != CLASSES.tolist():
        raise ValueError(f"Input mismatch for {name}")
    count = 1 if name in ("source_cnn", "dann") else 3
    frames = []
    for fold, rows in data.groupby("test_fold"):
        models = load_models(name, fold, count)
        x = torch.from_numpy(cache[rows.index.to_numpy()])
        for n in sorted({1, count}):
            frame = rows[KEY + ["layout", "nominal_hz"]].copy()
            frame[CLASSES.tolist()] = torch.cat([infer(models[:n], b) for b in x.split(32)]).numpy()
            frames.append(frame.assign(networks=n))
    predictions = pd.concat(frames, ignore_index=True)
    layout = "packed" if name in ("emg", "paired") else "canonical"
    check = predictions.query("layout == @layout and networks == @count")
    replay = aggregate_windows(check, equal_rate=False).set_index(KEY).sort_index()
    saved = pd.read_csv(directory / "participant_predictions.csv").query("condition=='photic'").set_index(KEY).sort_index()
    pd.testing.assert_index_equal(replay.index, saved.index)
    assert replay.prediction.equals(saved.prediction) and len(saved) == 73
    error = np.abs(replay[CLASSES] - saved[CLASSES]).to_numpy().max()
    if not error < 0.001:
        raise ValueError(f"{name} replay discrepancy {error}")
    scores = {}
    for n, rows in predictions.query("layout=='packed'").groupby("networks"):
        pooled = aggregate_windows(rows, equal_rate=True)
        assert len(pooled) == pooled.subject.nunique() == 73 and len(rows) == 255
        scores[int(n)] = float(recalls(pooled).mean())
    return scores, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--device", choices=["cpu", "both"], default="both" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "efficiency")
    args = parser.parse_args()
    if min(args.threads, args.warmup, args.repeats) < 1:
        parser.error("Use positive thread, warm-up and repeat counts")
    args.devices = ["cpu", "cuda"] if args.device == "both" else ["cpu"]
    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(args.threads)
    out = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print(out, flush=True)
    data = manifests()
    hashes = verify_raw(data)
    scores = {}
    errors = {}
    with tempfile.TemporaryDirectory(dir=out) as temp:
        cache, channels = build_cache(data, Path(temp) / "windows.bin")
        try:
            samples = cache[data.query("layout=='packed' and test_fold==1").index.to_numpy()].copy()
            for name in RUNS:
                scores[name], errors[name] = evaluate(name, data, cache, channels)
                print(f"{name} replay verified, maximum error {errors[name]:.6g}", flush=True)
        finally:
            close_memmap(cache)
    rows = []
    timings = {}
    context = multiprocessing.get_context("spawn")
    for name, variants in scores.items():
        for count, accuracy in variants.items():
            with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
                result, measured = pool.submit(profile, name, count, samples, args).result()
            for device, times in measured.items():
                timings[f"{name}_{count}_{device}_ms"] = times
            result["packed_equal_rate_ba"] = accuracy
            result["fold1_archive_bytes"] = (ROOT / "results" / RUNS[name] / "fold_1.pt").stat().st_size
            rows.append(result)
            print(name, count, accuracy, result["cpu_median_ms"], result.get("cuda_median_ms"), flush=True)
    pd.DataFrame(rows).to_csv(out / "efficiency.csv", index=False)
    pd.DataFrame(timings).to_csv(out / "latency_samples.csv", index=False)
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    files = [ROOT / "results" / run / f"fold_{i}.pt" for run in RUNS.values() for i in range(1, 6)]
    metadata = dict(cpu=cpu, platform=platform.platform(), python=platform.python_version(),
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if "cuda" in args.devices else None,
                    settings=vars(args), runs=RUNS, channels=channels, raw_sha256=hashes,
                    checkpoint_sha256={str(f.relative_to(ROOT)): checksum(f) for f in files},
                    script_sha256=checksum(Path(__file__)), max_replay_probability_error=errors,
                    timing_windows=len(samples), timing_fold=1, batch_size=1, dtype="float32",
                    latency="Warm device-resident forward, softmax and seed mean. CUDA synchronized. Excludes preprocessing, transfers and participant aggregation.",
                    operations="Conv and matrix products only. Two FLOPs per MAC. FFTs counted separately. Excludes elementwise ops, pooling and normalization.",
                    memory="Fresh worker process peak RSS through CPU benchmark. CUDA peak allocated tensors during timed inference, including model and one input.",
                    accuracy="Five held-out folds, seed_0 or all saved seeds, 73 participants, 255 packed windows, equal-rate pooling.")
    (out / "run.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
