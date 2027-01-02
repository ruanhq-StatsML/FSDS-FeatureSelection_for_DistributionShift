"""Separate archival values only. Supply FSDS_JoE_Reformulation.tex and the Overleaf ZIP."""
import hashlib, csv, io, re, sys, zipfile, collections
from pathlib import Path
tex,pack=map(Path,sys.argv[1:])
assert hashlib.sha256(tex.read_bytes()).hexdigest()=='3118ad092c9b922fafcdd9c13e7e066fcface7a26f225a44601a1d349e7dbcd5'
assert hashlib.sha256(pack.read_bytes()).hexdigest()=='2917eda84a05a7f45dab14bbf79429583b73926c2c82d5ce68eb841e4f19062b'
rows=[]
def record(panel,design,method,AUC,metric,score,member,scope,notice=''):
    assert 0<=float(AUC)<=1 and 0<=float(score)<=1
    rows.append(dict(origin='archived_JoE_no_refit',panel=panel,design=design,scope=scope,method=method,AUROC=AUC,metric=metric,score=score,source=member,notice=notice))
lines=tex.read_text().splitlines()
def fields(s):
    return [re.sub(r'\\textbf\{([^}]+)\}',r'\1',x.strip()) for x in s.split('\\\\')[0].split('&')]
for i,s in enumerate(lines,1):
    if 1435<=i<=1478:
        if s.startswith('\\multirow'): panel=s.split('{')[-1].split('}')[0]
        elif s.startswith(' &'):
            _,method,auc,hits,*_=fields(s)
            note='Conflicting PO precision 0.400 in tab:pooled_fsds. Pooled_comparison and planted-cov-concept report 0.200.' if panel=='SECOM' and method=='PO-risk' else ''
            record(panel,'SNR1.5, k10, source-SD mean lift',method,auc,'P@10',hits,f'{tex.name} L{i} tab:planted-cov-concept','covariate',note)
    if 1404<=i<=1417 and s.count('&')==16:
        a=fields(s)
        for j,p in enumerate(['SECOM','Diabetes130']):
            record(p,'max_feature split',a[0],a[9+j*4],'P@10',a[10+j*4],f'{tex.name} L{i} tab:pooled_comparison','covariate')
            if a[0] in ['RF-LOCO','HSIC-LOCO',r'\(\ell_1\) spec',r'\(\Delta\)SHAP','knockoff',r'PermuCATE\(^{*}\)']:
                record(p,'random split, added methods',a[0],a[1+j*4],'P@10',a[2+j*4],f'{tex.name} L{i} tab:pooled_comparison','covariate','2 completed replicates' if j==0 and a[0].startswith('PermuCATE') else '')
    if 1333<=i<=1342 and s.count('&')==8:
        a=fields(s)
        record('TabReD','9 task-by-split tables',a[0],a[-2],'F1@10',a[-1],f'{tex.name} L{i} tab:tabred-planted-shift','covariate')
assert len([r for r in rows if 'planted-cov-concept' in r['source']])==35
assert len([r for r in rows if r['panel']=='TabReD'])==9
z=zipfile.ZipFile(pack)
for key,panel,scope in [('fsdsfmow','FMoW','covariate-dominated'),('fsdschrono','ChronoBerg','covariate-dominated'),('fsdswhyshift','WhyShift','mixed covariate and concept'),('advcsdrift50part2','Adversarial 50%','covariate'),('fgsm50maincsminorcd','FGSM 50%','mixed covariate-dominated'),('rfvimphorseraceappendix1','','covariate'),('rfvimphorseraceappendix2','','covariate-dominated'),('syntheticdataperf','8 tabular tables','covariate column')]:
    member='results_csv/'+key+'.csv'
    for r in csv.DictReader(io.StringIO(z.read(member).decode('utf-8-sig'))):
        if key=='rfvimphorseraceappendix1' and not r['shift_type'].startswith(('gamma','shift')):continue
        if key=='advcsdrift50part2' and r['shifttype']!='cs':continue
        record(panel or r['scenario'],r.get('shift_type','aggregate'),r['method'],r.get('avgAUC',r.get('covariateshiftAUC')),'F1',r.get('avgF1',r.get('covariateshiftF1')),member,scope)
dest=Path(__file__).resolve().with_name('historical.csv')
with dest.open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
print(len(rows),collections.Counter(x['panel'] for x in rows))
