from pathlib import Path
import csv,json
base=Path(__file__).resolve().parent
def read(f):
    return list(csv.DictReader((base/'results'/(f+'.csv')).open()))
def num(x):
    return None if x=='' else round(float(x),6)
cases={}
for row in read('all_settings'):
    key=tuple(row[i] for i in ['suite','panel','kind','level','n','p','k'])
    case=cases.setdefault(key,[])
    meth=row['method'];t=int(row['trees'])
    if t and t!=150:meth+=' · '+str(t)
    case.append([meth]+[num(row[x]) for x in ['f1','auc','adjusted','frac','split','domain_auc','reps','f1_lo','f1_hi','all_split','hits']])
from collections import defaultdict
from statistics import mean
for tag in ['shadow_check','tree_control']:
    by=defaultdict(list)
    for r in read(tag):
        by[(r['panel'],r['kind'],r['level'],r['method'])].append(r)
    for key,case in cases.items():
        if key[0]!='pools' or key[2]=='clean':continue
        for m in (['RF-Shadow','RF-PIMP','RF-Boruta'] if tag=='shadow_check' else ['RF-OOB-300','RF-MDI-300']):
            a=by[key[1:4]+(m,)]
            assert len(a)==5
            case.append([m]+[round(mean(float(t[k]) for t in a),6) for k in ('f1','auc','adjusted','frac')]+[None,None,5,None,None,None,mean(int(t['hits']) for t in a)])
for row in read('all_methods_long'):
    key=('census',row['panel'],row['task'],row['density'],row['n'],row['p'],row['k'])
    suffix={'X':'','fixed':' · Y','index':' · 行号'}[row['arm']]
    cases.setdefault(key,[]).append([row['method']+suffix]+[num(row[x]) for x in ['f1','auc','adjusted','frac','split','domain_auc']]+[1,None,None,num(row['all_split']),num(row['hits'])])
ranks=[]
for row in read('leaderboards'):
    ranks.append([row['group'],row['method']]+[num(row[k]) for k in ['f1','auc','adjusted','frac','settings','chance']])
for row in read('verified18'):
    if row['kind']=='all' and row['level']=='all':
        ranks.append(['复核 18 种方法 / 420 个设置',row['method']]+[num(row[k]) for k in ['f1','auc','adjusted','frac']]+[420,next(x[-1] for x in ranks if x[0]=='panels420')])
for row in read('census_leaders'):
    if row['group']=='empirical':
        name={'X':'全方法','index':'行号对照','fixed':'共享响应'}[row['arm']]+' / '+row['density']
        ranks.append([name,row['method']]+[num(row[k]) for k in ['f1','auc','adjusted','frac','cases','chance']])
for row in read('panel_means'):
    if row['kind']=='clean':continue
    name='复核' if row['suite']=='recheck' else '冻结'
    name+=' / '+row['kind']+' / '+row['level']
    ranks.append([name,row['method']]+[num(row[k]) for k in ['f1','auc','adjusted','frac']]+[53 if row['level']=='sparse' else 52,num(row['chance'])])
data=json.dumps([[*k,v] for k,v in cases.items()],ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
s=(base/'explorer.template').read_text().replace('@@data@@',data).replace('@@ranks@@',json.dumps(ranks,ensure_ascii=False,separators=(',',':')))
(base/'paper'/'FSDS_Covariate_Explorer.html').write_text(s)
