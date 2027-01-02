"""Final mirror check. Only accept the exact original SHA of the full prepared frame.
Requires the same reconstructed directory as extension.py. For the mirror CSVs,
apply the archived preparation function after reading the unzipped CSV,
retaining original field order, target creation and splits. See extension3_mirrors.csv.
"""
import csv,sys
from pathlib import Path
import extension as e
from extension2 import read
def build(root):
    prior={r['tag']:r for r in read('extension2_availability.csv')}
    folders={'01c':'Groceries','02a':'Coupon','03a':'IranianTelecom','10a':'WeeklySales','11a':'SeoulBike','16a':'ItalianAir'}
    ref={r['tag']:r for r in csv.DictReader(open(root/'ext/summary/manifest.csv'))}
    checks=[]
    tags=[]
    for k in folders:
        p=root/'ext'/('p'+k[:2])/k[2]/'frame.csv'
        src=root/'ext/raw'/('mirror'+k)
        if not p.exists(): continue
        if e.sha(p.read_bytes())!=ref[k]['sha256']:
            prior[k]['status']='discarded, mirror does not reproduce the archived frame'
            continue
        tags.append(k)
        checks.append(dict(tag=k,mirror=src.with_suffix('.url').read_text().strip(),sha256_mirror=e.sha(src.read_bytes()),expected_sha256_frame=ref[k]['sha256'],match='exact'))
    e.SHORT.update(folders)
    e.OMIT.update({'charge','child'})
    e.build(root,prefix='extension3',only=tags)
    for r in read('extension3_availability.csv'):
        if r['tag'] not in tags:continue
        r['status']='verified, public mirror reproduces original frame SHA256, X only'
        prior[r['tag']]=r
    e.dump('extension3_availability.csv',list(prior.values()))
    e.dump('extension3_mirrors.csv',checks)
    x=set()
    for file in ('extension','extension2','extension3'):
        for row in read(file+'.csv'):
            assert row['dataset'] not in x
            x.add(row['dataset'])
    assert {r['dataset'] for r in prior.values() if r['dataset']}==x
    print('Accepted',len(x),'of',len(prior),'with',sum(k.startswith('Ext') for k in x),'external')
if __name__=='__main__':build(Path(sys.argv[1]))
