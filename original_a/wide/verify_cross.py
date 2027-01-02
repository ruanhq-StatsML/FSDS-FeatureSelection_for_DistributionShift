from cross import *
from holdout import holdout
from sklearn.ensemble import RandomForestClassifier
def check():
    for panel in [('pools','ACS_CO_AZ'),('pools','Pancreas')]:
        X,S,seed,Y,k=make(panel,'sparse')
        y=np.repeat([0,1],len(X)//2);p=X.shape[1]
        r=aux(X,S,seed,'shadow')
        for m,ref in [('RF-Shadow',fb.rfdom_shadow(X,y,seed+1)),('RF-PIMP',fb.rfdom_pimp(X,y,seed+2,10)),('RF-Boruta',fb.rfdom_boruta(X,y,seed+3,5))]:
            print(panel,m,np.max(abs(r[m]-ref)),flush=True)
            np.testing.assert_allclose(r[m],ref,atol=1e-10)
        a,b,w,z=train_test_split(X,y,stratify=y,test_size=.3,random_state=seed)
        def direct(A,B,j):
            f=RandomForestClassifier(n_estimators=100,max_features='sqrt',min_samples_leaf=round(np.sqrt(len(w))/2),random_state=seed+j,n_jobs=1).fit(A,w)
            return np.mean((f.predict_proba(B)[:,1]-z)**2)
        s=holdout(X,seed,'loco')['RF-LOCO']
        for j in [0,p//2,p-1]:
            d=direct(np.delete(a,j,axis=1),np.delete(b,j,axis=1),j)-direct(a,b,0)
            print(panel,'RF-LOCO',j,abs(s[j]-d),flush=True)
            np.testing.assert_allclose(s[j],d,atol=1e-10)
if __name__=='__main__':check()
