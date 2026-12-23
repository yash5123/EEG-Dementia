"""Offline consistency checks for the aggregate release. Python standard library only."""
import csv
from hashlib import sha256
from itertools import combinations, product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/aggregate"
CLASSES = ("AD","FTD","HC")
SEEDS = ("42","137","271","509","811")
CONDITIONS = ("eyes_closed","eyes_closed_matched","photic_equal_rate")
ARMS = ("source_only","dann","cdan","dann_lambda0","cdan_entropy","cdan_coral",
        "cdan_im","cdan_coral_im","cdan_entropy_coral_im","paired","emg_robust")
COMBINED = ROOT/"outputs/phase6b_efficiency/20261218T144217043061Z/combined_results.csv"


def check(test, message):
    if not test:
        raise ValueError(message)


def same(x,y):
    check(isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-11), f"Mismatch {x} vs {y}")


def read(name):
    path = BASE / name
    with path.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    check(rows and all(None not in r and None not in r.values() for r in rows), name)
    forbidden = {"subject","participant_id","blind_id","diagnosis_id","path","prediction","start_sample"}
    check(not forbidden.intersection(rows[0]), name)
    return rows


def index(name, *keys):
    rows = read(name)
    lookup = {tuple(row[k] for k in keys):row for row in rows}
    check(len(lookup)==len(rows), f"Repeated keys in {name}")
    return lookup


def verify_counts(row,counts):
    m = [[int(counts[f"true_{a}_pred_{b}"]) for b in CLASSES] for a in CLASSES]
    check(all(min(line)>=0 and sum(line)>0 for line in m), "Invalid counts")
    total = sum(map(sum,m))
    correct = sum(m[i][i] for i in range(3))
    same(total,row["participants"])
    same(correct,row["correct"])
    same(correct/total,row["accuracy"])
    for i,c in enumerate(CLASSES):
        actual = sum(m[i])
        predicted = sum(line[i] for line in m)
        same(m[i][i]/max(predicted,1),row["precision_"+c])
        same(m[i][i]/actual,row["recall_"+c])
        same(2*m[i][i]/(actual+predicted),row["f1_"+c])
    for k in ("precision","recall","f1"):
        same(mean(float(row[k+"_"+c]) for c in CLASSES),row["macro_"+k])
    same(row["macro_recall"],row["balanced_accuracy"])
    return tuple(map(sum,m))


def classification(folder,arms,counts):
    keys = ("arm","condition","seed")
    scores = index(folder+"/by_seed.csv",*keys)
    matrices = index(folder+"/confusion.csv",*keys)
    summary = index(folder+"/summary.csv",*keys[:2])
    check(set(scores)==set(matrices)==set(product(arms,CONDITIONS,SEEDS)),folder)
    check(set(summary)==set(product(arms,CONDITIONS)),folder)
    for k,row in scores.items():
        check(verify_counts(row,matrices[k])==counts,"Unexpected class supports")
    for k,row in summary.items():
        for metric in scores[k+(SEEDS[0],)].keys()-set(keys):
            values = [float(scores[k+(seed,)][metric]) for seed in SEEDS]
            same(mean(values),row[metric+"_mean"])
            same(stdev(values),row[metric+"_std"])
    return summary


def validate():
    lines = (BASE/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = set()
    for line in lines:
        h,name = line.split("  ",1)
        p = ROOT/name
        check(p.resolve().is_relative_to(ROOT) and p.suffix==".csv" and p not in files, name)
        check(sha256(p.read_bytes()).hexdigest()==h, f"Checksum mismatch in {name}")
        read(p)
        files.add(p)
    check(files==set(BASE.rglob("*.csv"))|{ROOT/"results/phase7/classification.csv",COMBINED},
          "Unexpected aggregate file set")
    print(f"Verified {len(files)} CSV checksums and structures.")
    primary = classification("controlled",ARMS,(28,18,27))
    classification("overlap_excluded",ARMS[:3],(25,18,26))
    legacy = index(ROOT/"results/phase7/classification.csv","arm","condition")
    check(legacy.keys()==primary.keys(),"Summary coverage")
    for k,row in legacy.items():
        for field in row.keys()-{"arm","condition"}:
            same(row[field], primary[k][field+"_mean"])
    additional = index("additional/classification.csv","experiment","run","protocol","variant","condition")
    for row in additional.values():
        verify_counts(row,row)
    print(f"Verified 165 main and 45 sensitivity seed scores, plus {len(additional)} additional evaluations.")
    folds = index("alignment/by_fold.csv","arm","seed","fold")
    seeds = index("alignment/by_seed.csv","arm","seed")
    alignment = index("alignment/summary.csv","arm")
    check(set(folds)==set(product(ARMS,SEEDS,"12345")) and set(seeds)==set(product(ARMS,SEEDS)), "Alignment coverage")
    for (arm,seed), row in seeds.items():
        for metric in ("mmd2","coral"):
            same(mean(float(folds[arm,seed,f][metric]) for f in "12345"),row[metric])
    for arm in ARMS:
        for metric in seeds[arm,SEEDS[0]].keys()-{"arm","seed"}:
            vals = [float(seeds[arm,s][metric]) for s in SEEDS]
            same(mean(vals),alignment[arm,][metric+"_mean"])
            same(stdev(vals),alignment[arm,][metric+"_std"])
    endpoints = CONDITIONS+("domain_ba","photic_probe_ba","rest_probe_ba")
    stats = index("statistics/scores.csv","endpoint","arm")
    check(set(stats)==set(product(endpoints,ARMS)), "Endpoint coverage")
    for (endpoint,arm), row in stats.items():
        if endpoint in CONDITIONS:
            m,sd = (primary[arm,endpoint]["balanced_accuracy_"+key] for key in ("mean","std"))
        else:
            m,sd = (alignment[arm,][endpoint+"_"+key] for key in ("mean","std"))
        same(m,row["mean"])
        same(sd,row["seed_sd"])
        check(0<=float(row["low"])<=float(row["high"])<=1,"Score interval")
    tests = index("statistics/contrasts.csv","endpoint","arm","reference")
    check(set(tests)=={(e,b,a) for e in endpoints for a,b in combinations(ARMS,2)}, "Contrast coverage")
    prior = 0
    for i,(key,row) in enumerate(sorted(tests.items(),key=lambda x:float(x[1]["p_raw"]))):
        endpoint,arm,ref = key
        same(100*(float(stats[endpoint,arm]["mean"])-float(stats[endpoint,ref]["mean"])),row["delta_pp"])
        p = float(row["p_raw"])
        check(0<=p<=1 and float(row["low_pp"])<=float(row["high_pp"]), "Invalid contrast")
        prior = min(1,max(prior,p*(len(tests)-i)))
        same(prior,row["p_holm_all_330"])
    sensitivity = index("statistics/alignment_sensitivity.csv","metric","arm","reference")
    check(len(sensitivity)==110, "Alignment contrasts")
    for (metric,arm,ref),row in sensitivity.items():
        gaps = []
        for fold in "12345":
            gap = mean(float(folds[arm,s,fold][metric])-float(folds[ref,s,fold][metric]) for s in SEEDS)
            same(gap,row["fold_"+fold])
            gaps.append(gap)
        same(mean(gaps),row["delta"])
    compute = index("compute/efficiency.csv","arm")
    combined = index(COMBINED,"arm")
    replay = index("compute/replay.csv","arm")
    settings = index("controlled/settings.csv","arm")
    check(set(compute)==set(combined)==set(settings)==set(replay)==set(product(ARMS)),"Model coverage")
    for k,row in compute.items():
        same(row["inference_params"],59981)
        same(row["dense_flops"],2*int(row["macs"]))
        same(replay[k]["changed_labels"],0)
        same(replay[k]["checkpoints"],25)
        for field in row.keys()-{"arm"}:
            same(row[field],combined[k][field])
        for condition in CONDITIONS:
            same(combined[k][condition],primary[k+(condition,)]["balanced_accuracy_mean"])
    print("Verified alignment summaries, 330 effect sizes and Holm corrections, 110 alignment contrasts and compute summaries.")


if __name__ == "__main__":
    validate()
