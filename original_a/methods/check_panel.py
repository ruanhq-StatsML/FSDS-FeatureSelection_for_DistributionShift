"""Seed-balanced warm check of FSL-Net-NP output. Use parent tables for comparisons."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean
values=defaultdict(list)
for r in csv.DictReader((Path(__file__).resolve().parent/'pool_scores.csv').open()):
    values[(r['panel'],r['kind'],r['level'],r['rep'])].append((float(r['score']),int(r['truth'])))
chips=defaultdict(list)
for (panel,kind,level,rep),v in values.items():
    k=sum(y for s,y in v);p=len(v)
    edge=sorted(v,reverse=True)[k-1][0]
    nt=sum(s==edge for s,y in v)
    hits=sum(s>edge and y for s,y in v)
    h=hits+(k-sum(s>edge for s,y in v))*sum(s==edge and y for s,y in v)/nt
    chips[kind,level].append((h/k,(h/k-k/p)/(1-k/p)))
for key,v in sorted(chips.items()):
    print(key,len(v),'mean F1 / adjusted F1',round(mean(row[0] for row in v),4),round(mean(row[1] for row in v),4))
