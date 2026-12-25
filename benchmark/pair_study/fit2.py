# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuçlar: docs/arastirma/2026-12-26-cift-kaynak-incelemesi.md
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
exec(open("/tmp/rt/setup3.py").read())
import signal, multiprocessing as mp
from scipy.optimize import least_squares
from astrai.wide.lensfit import adaptive_bins
def sol(f,s,a,b):
    w=1/s**2; X=np.stack([np.ones(len(f)),a-1,b-1]); G=(X*w)@X.T; G+=np.diag(np.diag(G))*1e-9+1e-12*np.eye(3); c=np.linalg.solve(G,(X*w)@f); return (f-c@X)/s
def fit2(e):
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError())); signal.alarm(90)
    try:
        z=Z.loc[e]; t,f,s=load(e); n=len(t); o=np.argsort(t); t,f,s=t[o],f[o],s[o]; tb,fb,sb=adaptive_bins(t,f,s,900); sb=np.hypot(sb,.0005*fb)
        t0,u0,te=z.t0lens1-2450000,min(max(abs(z.u0lens1),1e-3),8),z.tE_helio
        def res(p,T_,F_,S_): te_=math.exp(p[2]); return sol(F_,S_,A(T_,p[0],math.exp(p[1]),te_),A(T_,p[3],math.exp(p[4]),te_))
        base=np.abs(sol(fb,sb,A(tb,t0,u0,te),np.ones(len(tb))*1.0+1e-6*np.arange(len(tb)))); pk=[]
        for _ in range(3): j=int(np.argmax(base)); pk.append(tb[j]); base[np.abs(tb-tb[j])<max(.2*te,.3)]=0
        st=[(q,u) for q in pk for u in(.05,.5)]+[(t0+x*te,.4) for x in(-1.5,-.4,.4,1.5)]
        lo=np.array([t0-3*te-5,-8,math.log(te)-1.2,tb[0]-3*te,-8]); hi=np.array([t0+3*te+5,2.3,math.log(te)+1.2,tb[-1]+3*te,2.3]); sc=np.array([.1*te,.3,.2,.1*te,.3]); best=[]
        for t2,u2 in st:
            x0=np.clip([t0,math.log(u0),math.log(te),t2,math.log(u2)],lo+1e-6,hi-1e-6)
            r=least_squares(res,x0,args=(tb,fb,sb),x_scale=sc,bounds=(lo,hi),max_nfev=40); best.append((r.cost,r.x))
        best.sort(key=lambda v:v[0]); out=min(2*least_squares(res,p,args=(t,f,s),x_scale=sc,bounds=(lo,hi),max_nfev=12).cost for _,p in best[:2])
        one=lin(f,s,[A(t,t0,u0,te)])[0]
        return e,out-n,one-n
    except Exception as ex: return e,np.nan,np.nan
    finally: signal.alarm(0)
if __name__=="__main__":
    J=pd.read_csv("/tmp/rt/fit2_jobs.csv"); R=[]; s0=time.time()
    with mp.get_context("fork").Pool(2) as p:
        for i,(e,a,b) in enumerate(p.imap_unordered(fit2,J.e),1):
            R.append((e,a,b))
            if i%20==0: print(i,len(J),round(time.time()-s0),flush=True)
    J.merge(pd.DataFrame(R,columns=["e","iki","tek"]),on="e").to_csv("/tmp/rt/fit2.csv",index=False); print("BITTI")
