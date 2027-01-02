"""Out-of-core FSL-Net. Keep both domains and all columns in original order.
Only intermediate activations are tiled. Every BN uses the original full batch.
Run in wide/ with env.sh sourced, single-thread BLAS, local disk temp files.
"""
import os,sys,tempfile,shutil,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd().parent/'methods'))
import fsl_cpu as cpu
import fsl_port as f
from scipy.special import expit
def add(acc,x):
    # Continue the ordered axis-0 reduction without summing partial means.
    y=np.empty((len(x)+1,*x.shape[1:]),dtype=acc.dtype)
    y[0]=acc;y[1:]=x
    return y.sum(0)
def tiles(n,p):
    size=max(2,16384//p)
    for i in range(0,n,size):
        yield slice(i,min(i+size,n))
def spill():
    return tempfile.TemporaryFile(dir=Path.cwd(),buffering=0)
def write(fd,x):
    before=fd.tell()
    assert x.flags.c_contiguous
    if fd.write(x)!=x.nbytes:raise OSError('short activation write')
    if fd.tell()//(128<<20)>before//(128<<20):
        os.fdatasync(fd.fileno())
        os.posix_fadvise(fd.fileno(),0,fd.tell(),os.POSIX_FADV_DONTNEED)
def take(fd,s,p):
    x=np.empty((s.stop-s.start,p,64),'f')
    if fd.readinto(x)!=x.nbytes:raise OSError('short activation read')
    return x
def layer(n,p,src,conv,bn):
    fd=spill();mu=np.zeros(64);sd=np.zeros(64)
    for s in tiles(n,p):
        x=src(s)
        if len(x)==1 and x.shape[2]==64:
            y=cpu.conv(np.repeat(x,2,axis=0),conv)[:1]
        else:y=cpu.conv(x,conv)
        y=np.ascontiguousarray(y)
        write(fd,y)
        mu=add(mu,y.reshape(-1,64))
    mu/=n*p
    fd.seek(0)
    for s in tiles(n,p):
        d=take(fd,s,p).reshape(-1,64)-mu
        sd=add(sd,d*d)
    sd=np.sqrt(sd/(n*p)+1e-5)
    fd.seek(0)
    w=f.read_weights()
    def normalized(s):
        return (((take(fd,s,p)-mu)/sd)*w[bn+'.weight']+w[bn+'.bias']).astype('f')
    return fd,normalized
def embed(X,N):
    n,p=X.shape;pre='neural_embedding_net'
    old,get=layer(n,p,lambda s:X[s,:,None],pre+'.initial_conv',pre+'.initial_bn')
    res=None
    for i in range(5):
        name=pre+'.res_blocks.'+str(i)
        new=spill()
        def src(s):
            z=get(s)
            if res is not None:z+=take(res,s,p)
            write(new,z)
            return z
        tmp,g=layer(n,p,src,name+'.conv1',name+'.bn1')
        old.close()
        if res is not None:res.close()
        new.seek(0);res=new
        old,get=layer(n,p,lambda s:np.tanh(g(s)),name+'.conv2',name+'.bn2')
        tmp.close()
        if n*p>1000000:print('embedding block',i+1,flush=True)
    out=[np.zeros((p,64),'f') for j in range(2)]
    for s in tiles(n,p):
        z=get(s)+take(res,s,p)
        a=max(0,min(len(z),N-s.start))
        if a:out[0]=add(out[0],z[:a])
        if a<len(z):out[1]=add(out[1],z[a:])
    old.close();res.close()
    out[0]/=N;out[1]/=(n-N)
    return out
def moments(x):
    n,p=x.shape
    fd,get=layer(n,p,lambda s:x[s,:,None],'moment_extraction_net.initial_conv','moment_extraction_net.bn')
    out=np.zeros((p,64),'f')
    for s in tiles(n,p):out=add(out,np.maximum(0,get(s)))
    fd.close()
    return out/n
def stats(x,u):
    if x.size<1000000:return f.stats(x,u)
    chunks=[f.stats(x[:,s:s+128],u[:,s:s+128]) for s in range(0,x.shape[1],128)]
    a=np.vstack(chunks);a[:,106]=a[0,106]
    return a
def predict(x0,x1):
    cpu.enable()
    X=np.vstack((x0,x1)).astype('f');N=len(x0)
    if shutil.disk_usage('.').free<4*X.size*256+(512<<20):raise OSError('Insufficient scratch disk')
    v=X.std(0,dtype='d',ddof=1).astype('f')
    rng=np.ptp(X,axis=0)
    U=(X-X.min(0))/np.where(rng>0,rng,1)
    X=(X-X.mean(0,dtype='d').astype('f'))/np.where(v>0,v,1)
    X[:,v==0]=0
    ha,hb=embed(X,N)
    a=np.hstack((stats(X[:N],U[:N]),ha,moments(X[:N])))
    b=np.hstack((stats(X[N:],U[N:]),hb,moments(X[N:])))
    z=(a[:,0]-b[:,0])/(a[:,4]+1.e-5)
    D=(a-b)**2/(np.linalg.norm(a,axis=0)+1.e-5)
    p=np.column_stack([D,z])[None]
    h=f.blocks(f.bn(p,'prediction_net.initial_bn'),'prediction_net',7)
    return expit(f.conv(h,'prediction_net.final_conv')).ravel().astype(float)
def test():
    cpu.enable()
    for n,p in [(101,89),(200,500),(25,2500),(55,323)]:
        a=np.random.default_rng(2451).normal(size=(2*n,p)).astype('f')
        a[n:,:3]+=1
        idx=np.arange(p);x,y=a[:n,idx],a[n:,idx]
        expected=f.predict(x,y);actual=predict(x,y)
        print('check',n,p,np.max(abs(expected-actual)),flush=True)
        assert np.array_equal(expected,actual)
    print('FSL parity PASS',flush=True)
if __name__=='__main__':test()
