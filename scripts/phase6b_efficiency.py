"""Phase 6B. Batch-one CPU/CUDA inference and separate disposable CUDA training benchmarks."""
import io
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from benchmark_efficiency import Operations, measure_latency, peak_rss
from phase6b_alignment import audit, load, RUNS, COLS, distill, D
from evaluate_reverse_transfer import inventory, require
from train_source_cnn import PHOTO, OUTPUTS, build_cache, checksum, verify_raw
from train_spectral_cdan import close_memmap
import train_controlled_da as base
import train_da_ablations as extra
from phase6b_statistics import ARMS, C

WARMUP, REPEATS = 10, 20


@torch.no_grad()
def complexity(model, x):
    counter = Operations()
    with counter:
        model(x).softmax(1)
    counts = []
    def hook(layer, inputs, output):
        counts.append(output.numel()*layer.weight[0].numel())
    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m,(torch.nn.Conv1d,torch.nn.Linear))]
    model(x)
    for h in hooks:
        h.remove()
    expected = sum(counts)+19*model.spectral.extractor.band_mat.numel()
    require(counter.macs==expected and counter.transforms==19, "Unexpected operation count")
    return dict(macs=expected,dense_flops=2*expected,real_ffts=counter.transforms)


def deploy(path, arm, x):
    model = load(path, arm, "cpu")
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        before = model(x)
        if hasattr(model,"domain"):
            del model.domain
        torch.testing.assert_close(model(x),before,atol=0,rtol=0)
    state = io.BytesIO()
    torch.save(model.state_dict(),state)
    return model,dict(training_params=total,inference_params=sum(p.numel() for p in model.parameters()),
                      inference_file_bytes=state.tell(),checkpoint_bytes=path.stat().st_size)


def cpu_memory(path,arm,samples):
    # One new process per arm. This includes the interpreter and imported libraries.
    torch.set_num_threads(1)
    x = torch.from_numpy(samples)
    model,_ = deploy(path,arm,x[:1])
    with torch.inference_mode():
        for window in x.split(1):
            model(window).softmax(1)
    return peak_rss()


@torch.inference_mode()
def replay(model, x, rows, ref, device):
    model.to(device)
    prob = model(x.to(device)).softmax(1).cpu().numpy()
    table = pd.DataFrame(prob,columns=COLS)
    table["subject"] = rows.subject.to_numpy()
    table["hz"] = rows.nominal_hz.to_numpy()
    avg = table.groupby(["subject","hz"])[COLS].mean().groupby(level=0).mean()
    saved = ref[ref.condition=="photic_equal_rate"].set_index("subject").loc[avg.index]
    err = np.abs(avg.to_numpy()-saved[COLS].to_numpy()).max()
    mismatch = int((avg.idxmax(axis=1)!=saved.prediction).sum())
    require(np.isfinite(err), "Nonfinite probabilities")
    if device=="cuda":
        require(err<1e-4 and mismatch==0, f"CUDA replay mismatch: {err}, {mismatch}")
    return float(err), mismatch


def inference(jobs,data,cache,out):
    stats, samples = [], []
    hashes = pd.read_csv(C/"fold_alignment.csv").set_index(["arm","fold","seed"]).sha256
    config = SimpleNamespace(devices=["cpu","cuda"], warmup=WARMUP, repeats=REPEATS)
    lookup = {(arm,fold,seed):(path,ref) for path,arm,fold,seed,ref in jobs}
    rng = np.random.default_rng(42)
    for fold in base.FOLDS:
        rows = data[(data.test_fold==fold)&(data.dataset==PHOTO)]
        windows = torch.from_numpy(cache[rows.index.to_numpy()])
        for j,seed in enumerate(base.SEEDS):
            # Identical window sequence across arms. Rotate inputs across seeds.
            x = windows.roll(-j*REPEATS,0)
            for arm in rng.permutation(ARMS).tolist():
                path,ref = lookup[arm,fold,seed]
                digest = checksum(path)
                require(hashes.loc[arm,fold,seed]==digest, "Checkpoint mismatch")
                model, info = deploy(path,arm,x[:1])
                tags = dict(arm=arm,fold=fold,seed=seed)
                info.update(complexity(model,x[:1]),**tags,sha256=digest)
                if not stats:
                    measure_latency([model],x,SimpleNamespace(devices=config.devices,warmup=50,repeats=1),{})
                for device in config.devices:
                    info[device+"_max_error"], info[device+"_changed_labels"] = replay(model,windows,rows,ref,device)
                model.cpu()
                times = measure_latency([model],x,config,info)
                info.pop("cpu_peak_process_bytes")
                samples.extend(dict(**tags,repeat=k,cpu_ms=a,cuda_ms=b)
                               for k,(a,b) in enumerate(zip(times["cpu"],times["cuda"])))
                stats.append(info)
                del model
            print(f"{len(stats)}/275 checkpoints benchmarked",flush=True)
    frame = pd.DataFrame(stats)
    latency = pd.DataFrame(samples)
    require(len(frame)==275 and len(latency)==5500,"Incomplete benchmark")
    frame.to_csv(out/"checkpoints.csv",index=False)
    latency.to_csv(out/"latency_samples.csv",index=False)
    metrics = ["training_params","inference_params","inference_file_bytes","macs","dense_flops","real_ffts"]
    require((frame.groupby("arm")[metrics].nunique()==1).all().all(),"Inconsistent model")
    result = frame.groupby("arm")[metrics].first()
    result["cuda_inference_peak_bytes"] = frame.groupby("arm").cuda_peak_allocated_bytes.max()
    for device in config.devices:
        g = latency.groupby("arm")[device+"_ms"]
        result[device+"_median_ms"] = g.median()
        result[device+"_p95_ms"] = g.quantile(.95)
    result.to_csv(out/"inference.csv")
    return result,lookup


def overhead(data,cache,out):
    source,target,test = distill.partition(data,1)
    teacher = pd.read_csv(D/"teacher_targets.csv")
    prior = distill.build_lateral_profile(torch,json.loads((D/"run.json").read_text())["channels"],torch.device("cuda"))
    pd.read_csv(D/"timings.csv").groupby("arm").seconds.agg(["count","median","sum"]).to_csv(out/"archived_distillation_seconds.csv")
    require(set(source.subject).isdisjoint(test.subject) and list(target)==["subject"],"Invalid split")
    rng = np.random.default_rng(271)
    measurements = []
    for seed in [None,42,137,271]:
        targets = teacher[(teacher.fold==1)&(teacher.seed==(seed or 811))].set_index("subject")
        require(set(targets.index)==set(source.subject),"Incorrect teacher")
        soft = np.full((len(cache),3),np.nan,dtype=np.float32)
        soft[target.index]=targets.loc[target.subject,COLS].to_numpy()
        for arm in rng.permutation(ARMS).tolist():
            train = base.train if arm in base.ARMS else extra.train
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if arm in distill.ARMS:
                model,_ = distill.student(cache,source,target,soft,(seed or 811)*10+1,1,torch.device("cuda"),arm,prior)
            else:
                model,_ = train(cache,source,None if arm=="source_only" else target,arm,
                            (seed or 811)*10+1,1,torch.device("cuda"))
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            if seed is not None:
                measurements.append(dict(arm=arm,seed=seed,fold=1,seconds=seconds,
                                         cuda_peak_bytes=torch.cuda.max_memory_allocated()))
            del model
        print("Training timing round",seed or "warmup",flush=True)
    df = pd.DataFrame(measurements)
    df.to_csv(out/"training_samples.csv",index=False)
    return df.groupby("arm").agg(cuda_one_epoch_s=("seconds","median"),
                                 cuda_training_peak_bytes=("cuda_peak_bytes","max"))


def main():
    torch.set_num_threads(1)
    require(torch.cuda.is_available() and "4050" in torch.cuda.get_device_name(),"Expected laptop RTX 4050")
    out = OUTPUTS/"phase6b_efficiency"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print(out,flush=True)
    data,people,_ = inventory()
    jobs,meta,_ = audit(data,people)
    require(verify_raw(data)==meta["raw"],"EEG changed")
    print("Verified manifests and raw inputs. Preparing EEG.",flush=True)
    with TemporaryDirectory(dir=out) as temp:
        cache,channels = build_cache(data,Path(temp)/"windows.bin")
        try:
            require(list(channels)==meta["channels"],"Channels changed")
            result,lookup = inference(jobs,data,cache,out)
            result = result.join(overhead(data,cache,out))
            windows = cache[data[(data.test_fold==1)&(data.dataset==PHOTO)].index.to_numpy()]
        finally:
            close_memmap(cache)
    for arm in ARMS:
        with ProcessPoolExecutor(max_workers=1) as pool:
            peak = pool.submit(cpu_memory,lookup[arm,1,42][0],arm,windows).result()
        result.loc[arm,"cpu_worker_peak_rss_bytes"] = peak
        print("CPU memory checked",arm,flush=True)
    result["training_ratio"] = result.cuda_one_epoch_s/result.loc["source_only","cuda_one_epoch_s"]
    result.to_csv(out/"efficiency.csv")
    cpu = platform.processor()
    if platform.system()=="Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k,"ProcessorNameString")[0]
    details = dict(cpu=cpu,gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                   python=platform.python_version(),platform=platform.platform(),threads=1,seed=42,
                   alignment=C.name,runs=[p.name for _,p in RUNS],warmups_per_checkpoint=WARMUP,repeats=REPEATS,
                   hashes={p.name:checksum(p) for p in [Path(__file__),Path(__file__).with_name("benchmark_efficiency.py")]},
                   latency="One float32 19x1000 window, single network and softmax, CUDA synchronized. No preprocessing, transfers, pooling across windows or file IO. Random arm order per fold and seed.",
                   memory="CUDA peak allocated tensors, CPU fresh process peak RSS including imports and load for fold 1 seed 42.",
                   compute="Conv and matrix MACs per window, two FLOPs per MAC. FFTs separate. Excludes normalization, activations, pooling and other elementwise operations.",
                   training="Disposable fold 1 one-epoch CUDA fits, initialization through last step, including model construction and batch transfers. One warmup per arm then three seeds. No evaluation or checkpoint IO. Student overhead excludes the shared teacher, whose original timings include fitting and target generation.")
    (out/"run.json").write_text(json.dumps(details,indent=2))
    print(result.to_string(),flush=True)
    print("Completed",out)


if __name__=="__main__":
    main()

