"""Check regenerated scores against one seed in each parent archive, plus unfiltered FSDS."""
from run import *
from zipfile import ZipFile
import argparse,io
def check(direct,periodic):
 s=SEEDS[0]
 X,out,change=scores(s)
 errors=[]
 def check_score(a,b):
  np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-9)
  errors.append(float(abs(a-b).max()))
 with ZipFile(direct) as f:
  old=np.load(io.BytesIO(f.read(f'fits/s{s}.npz')))['score']
  for b,basis in enumerate(['raw','squares','degree2']):
   for i,kind in enumerate(['gap','correction']):
    for j,a in enumerate([.2,5000]):
     name=f'{kind}_{basis}_R{a}'
     for k in range(5):
      check_score(out[name][k*7:k*7+5],old[i,b,j+2,k*7:k*7+5][::-1])
     check_score(out[name][-1],old[i,b,j+2,-1])
 print('Direct matched: max absolute error',max(errors));errors.clear()
 with ZipFile(periodic) as f:
  for basis in ['raw','squares','degree2','H3_add','Fourier','degree3','union']:
   old=np.load(io.BytesIO(f.read(f'scores/{basis}_{s}.npz')))['score']
   for j,a in enumerate([.2,5000]):
    name=f'correction_{basis}_R{a}'
    for k in range(8):
     check_score(out[name][(5+k)*7:(5+k)*7+5],old[j+2,k*7:k*7+5][::-1])
    check_score(out[name][-1],old[j+2,-1])
 print('Nonlinear matched: max absolute error',max(errors));errors.clear()
 import importlib
 importlib.reload(ridge)
 _,Y,W,_=sample(s)
 keep=[0,6,26,41,61,90,91]
 folds=StratifiedKFold(2,shuffle=True,random_state=s)
 data=[ridge.fold_fit(X,Y[keep],W,np.zeros_like(Y[keep]),ii,jj,s,i)[0] for i,(ii,jj) in enumerate(folds.split(X,W))]
 full=np.mean(data,axis=0)
 for m in METHODS:
  t=m.split('-')[-1]
  ix=ridge.FINAL.index(t if t=='RidgeCV' else t.replace('Ridge','Ridge '))+len(ridge.FINAL)
  check_score(out[m][keep],full[ix])
 print('FSDS-Ridge matched: max absolute error',max(errors))
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('direct')
 ap.add_argument('periodic')
 args=ap.parse_args()
 setup()
 check(args.direct,args.periodic)
