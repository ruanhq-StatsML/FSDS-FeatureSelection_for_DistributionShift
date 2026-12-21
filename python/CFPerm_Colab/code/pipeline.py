"""Entry point for running, auditing and reporting the original A/B experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

base=Path(__file__).resolve().parent.parent
os.chdir(base)
code=base/"code"
py=sys.executable
rs=os.getenv("RSCRIPT","Rscript")


def command(*args):
    print(" ".join(map(str,args)),flush=True)
    subprocess.run(list(map(str,args)),check=True)


def collect(stage):
    out=Path(stage)/"results"
    command(py,code/"status.py","--stage",stage)
    status=json.loads((out/"runtime.json").read_text())
    if not status["complete"]:
        raise SystemExit(f"{stage} incomplete. See {out}/status_by_cell.csv")
    command(py,code/"check_design.py","--stage",stage,"--out",out)
    command(py,code/"results.py","--stage",stage)
    command(rs,code/"audit_matrices.R",out)
    command(rs,code/"plot.R",out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["start","run","collect","check","report","status"])
    p.add_argument("--stage",choices=["pilot","main"],default="pilot")
    p.add_argument("--jobs",type=int,default=9)
    p.add_argument("--sklearn",action="store_true")
    args=p.parse_args()
    if args.jobs<1: p.error("jobs must be positive")
    if args.action in ("run","start"):
        if not args.sklearn:
            command(py,code/"native/build.py")
        command(py,code/"test_rf.py")
    stages=["pilot","main"] if args.action=="start" else [args.stage]
    for stage in stages:
        out=Path(stage)/"results"
        if args.action=="status":
            command(py,code/"status.py","--stage",stage,"--out",Path(stage)/"progress","--quick")
            continue
        if args.action in ("run","start"):
            try:
                command(py,"-u",code/"run.py","--stage",stage,"--jobs",args.jobs,
                        *(["--sklearn"] if args.sklearn else []))
            except subprocess.CalledProcessError:
                command(py,code/"status.py","--stage",stage)
                raise
        if args.action in ("collect","run","start"): collect(stage)
        if args.action=="check":
            command(py,code/"test_rf.py")
            command(rs,code/"audit_matrices.R",out)
            if stage=="pilot": command(py,code/"registry_check.py")
        if args.action in ("report","collect","run","start"):
            command(py,code/"report.py","--stage",stage)


if __name__=="__main__":
    main()
