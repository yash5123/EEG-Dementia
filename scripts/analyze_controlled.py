"""Use explicitly selected full runs for alignment, statistics and compute measurements."""
import argparse
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits
import phase6b_alignment as align
import phase6b_statistics as stats
from run_controlled import inventory
from export_aggregates import controlled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check","alignment","statistics","compute","aggregate"])
    for option in ("baseline","ablations","distillation"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--alignment", type=Path)
    parser.add_argument("--device", choices=["cuda","cpu"],default="cpu")
    parser.add_argument("--skip-umap",action="store_true")
    args = parser.parse_args()
    a,b,d = (p.resolve() for p in (args.baseline,args.ablations,args.distillation))
    align.phase2.REFERENCE = align.distill.REFERENCE = a
    align.original.RUNS = [(align.phase1,a),(align.phase2,b)]
    align.RUNS = align.original.RUNS + [(align.distill,d)]
    align.D = d
    align.inventory = inventory
    if args.stage in ("check","alignment"):
        sys.argv = [sys.argv[0],"--device",args.device]
        if args.stage=="alignment":
            sys.argv.append("--run")
        if args.skip_umap:
            sys.argv.append("--skip-umap")
        with threadpool_limits(limits=1):
            align.main()
        return
    data, people, _ = inventory()
    align.audit(data,people)
    if args.stage=="aggregate":
        out = stats.OUT/"aggregate_runs"/a.name/b.name/d.name
        controlled([a,b,d],out)
        print("Aggregate scores and confusion counts written to",out)
        return
    if args.alignment is None:
        parser.error("Select --alignment for statistics and compute")
    stats.A,stats.B,stats.D,stats.C = a,b,d,args.alignment.resolve()
    if args.stage=="statistics":
        with threadpool_limits(limits=1):
            stats.main()
    else:
        import phase6b_efficiency as compute
        compute.inventory = inventory
        compute.main()


if __name__=="__main__":
    main()
