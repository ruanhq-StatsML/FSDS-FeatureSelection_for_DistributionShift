"""Additional frames found after the first 30. Same caller and directory as extension.py.

For cropped p05, place LF-terminated UTF8 excerpts of creditcard_part1.csv and
creditcard_part2.csv with headers and first 6500 / 10000 data rows under
main/p05/part1.csv and part2.csv. Git revision ef21b31d22f957d8ff238dfb626ea5e59578681c
of shiroonigami23-ui/Bank-Security. Matching blob IDs were observed on retrieval.
"""
import sys
import pandas as pd
from pathlib import Path
import extension as e
from extension import sha
import csv
def card(root):
    p=root/'main/p05'
    digests=['8c5e8ef2071274cdf48fb3b357e61301f19d36153409aa08b260b99c3cc9c2be',
             '1cee738fab1ba6f17c60ca30fa692bb8b2f4d73a1b5592c599185e578cf8efe8']
    columns=[f'V{k}' for k in range(1,29)]
    data=[]
    for i,h in enumerate(digests,1):
        src=p/f'part{i}.csv'
        assert sha(src.read_bytes())==h
        d=pd.read_csv(src,usecols=['Time']+columns,float_precision='round_trip')
        # Keep the label-independent stride of the archived study only.
        d=d.iloc[::25].copy()
        for col in columns:d[col]=d[col].map(lambda x:float(format(x,'.6f')))
        d['W']=d.Time.ge(86400).astype(int)
        data.append(d.rename(columns={'Time':'$sec'}))
    z=pd.concat(data)
    assert z['$sec'].max()<129600 and len(z)==660 and z.W.nunique()==2
    z.to_csv(p/'frame.csv',index=False)

def read(name):
    with (e.HERE/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def build(root):
    card(root)
    tags=['03','05','04b','13a','16b']
    e.SHORT.update({'04b':'CrossSell','13a':'KarlanList','16b':'Marylebone'})
    e.OMIT.update({'MonthlyRevenue','TotalRecurringCharge','PercChangeRevenues','Age','Driving_License','Previously_Insured','Annual_Premium'})
    e.build(root,prefix='extension2',only=tags)
    rr=read('extension2.csv')
    for row in rr:
        if row['tag']=='05':
            row['subset']='Cropped first 6500 + 10000 rows from the two source parts, taking every 25th within each, time <129600. No label-based oversampling. PCA columns only.'
            row['excluded']='Time|W|Amount|Class'
    e.dump('extension2.csv',rr)
    prior={r['tag']:r for r in read('extension_availability.csv')}
    for row in read('extension2_availability.csv'):
        if row['tag'] not in tags:continue
        if row['tag']=='05':row['status']='verified, cropped, label-independent stride, PCA only'
        prior[row['tag']]=row
    e.dump('extension2_availability.csv',list(prior.values()))
if __name__=='__main__':build(Path(sys.argv[1]))
