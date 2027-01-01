"""From the unpacked package directory: python examples/quickstart.py ~/Downloads/optiver-features-6"""
from pathlib import Path
import argparse
from optiver_attribution.dataset import prepare
from optiver_attribution.model import train
from optiver_attribution.audit import audit

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    prepare(args.folder,args.folder/"train.csv",dest="data")
    for view in ("early","late"):
        train("data","results",view)
    importance,contrasts=audit("data","results")
    print(contrasts["late_minus_early"])
