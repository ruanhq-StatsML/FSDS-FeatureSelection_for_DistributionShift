import argparse
from .model import train

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["fit"])
    parser.add_argument("--view",choices=["early","late","clean200","posted"],required=True)
    parser.add_argument("--data",default="data")
    parser.add_argument("--output",default="results")
    parser.add_argument("--repeats",type=int,default=12)
    args=parser.parse_args()
    train(args.data,args.output,args.view,args.repeats)
