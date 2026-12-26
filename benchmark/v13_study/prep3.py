import numpy as np
from astrai.wide.prepare import prepare,lonely,error_scale,MAX_GAP
def excess(t,f,s,trim=.10,width=1.0):
    """Günlük kutularda doğruya göre indirgenmiş χ²; en yüksek kutular (olay) atılır. Gauss'ta ~1 olacak biçimde düzeltilir."""
    k=np.floor((t-t[0])/width).astype(int); u,first,n=np.unique(k,return_index=True,return_counts=True); out=[]
    for a,c in zip(first,n):
        if c<20: continue
        x,y,w=t[a:a+c],f[a:a+c]/s[a:a+c],1/s[a:a+c]; A=np.c_[w,w*(x-x.mean())]; b=np.linalg.lstsq(A,y,rcond=None)[0]; out.append((((y-A@b)**2).sum()/(c-2),c))
    if len(out)<20: return 1.
    q=np.array(out); o=np.argsort(q[:,0]); q=q[o[:int(len(o)*(1-trim))]]
    n_=np.median(q[:,1]); z=np.sort(np.random.default_rng(0).chisquare(n_-2,20000)/(n_-2)); corr=z[:int(20000*(1-trim))].mean()
    return float(q[:,0].mean()/corr)
def p_(t,m,e): return prepare(t,m,e)
def x_(t,m,e,trim=.10):
    t,m,e,i=prepare(t,m,e); f=10**(-.4*(m-np.median(m))); s=f*e*.921034; k=max(excess(t,f,s,trim),1.)**.5; return t,m,e*k,{**i,"ek":k}
def none(t,m,e): return t,m,e,{}
def c_(t,m,e):
    """x_ + ikinci tek nokta temizliği daha sıkı (4σ)"""
    import astrai.wide.prepare as P; old=P.CLIP; P.CLIP=4.
    try: return x_(t,m,e)
    finally: P.CLIP=old
VAR=dict(p=p_,x=x_,c=c_,n=none)
