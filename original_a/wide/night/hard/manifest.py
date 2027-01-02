from report import H,save
from ratio_report import describe
from ratio import PANEL,RS,plan_r,plan,SN,L
def build():
    h=[]
    for b,k,m,j in plan():
        p,n=L.BATCHES[b];h.append(dict(batch=b,p=p,n_per_domain=n,p_over_n=p/n,k=k,mechanism=m,SNR=SN[j],reps=30))
    r=[dict(**describe(*c),scope='balanced' if c[0]/c[1] in RS else 'high_ratio_tail',reps=30) for c in plan_r()]
    assert len(r)==15435 and len(h)==23520
    save('hard_design.csv',h);save('ratio_design.csv',r)
    print('designs',len(h),len(r))
if __name__=='__main__':build()
