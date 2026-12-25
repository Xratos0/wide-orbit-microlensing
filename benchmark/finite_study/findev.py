# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuç: docs/arastirma/2026-12-26-sonlu-kaynak-gelistirme.md
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
exec(open("/tmp/rt/setup3.py").read())
import multiprocessing as mp
from pathlib import Path
from astrai.wide import finite as FI
from benchmark import heavy_rows as HR, vet_binml_rows as R, vet_sim as VS
from benchmark.vet_rows import TE_POOL
CV=[Path("/tmp/vet/"+x) for x in ("end_test9","test4","heavy_test5","heavy_train","flare_test6")]
def init():
    HR._init("/tmp/binml/repo","."); v=VBMicrolensing.VBMicrolensing(); v.RelTol=v.Tol=1e-3; G.update(v=v,te=np.load(TE_POOL))
G={}
def curve(n):
    if n.startswith("ev-"): d=np.load(next(c/f"{n}.npz" for c in CV if (c/f"{n}.npz").exists()))
    elif n.startswith("sim-"): _,s,k,i=n.split("-"); d=VS.draw(k,np.random.default_rng([int(s),VS.KINDS.index(k),int(i)]),G["te"],G["v"])
    elif n.startswith("test9-"): _,k,i=n.split("-"); d=R.draw(k,6_000_000+int(i))
    elif n.startswith("binml-test6-"): _,_,k,i=n.split("-"); d=R.draw(k,3_000_000+int(i))
    else: _,k,i=n.split("-"); d=R.draw(k,int(i))
    return [np.asarray(d[k],float) for k in "tme"]
def work(a):
    e,fit=a; s=time.time()
    try: return {"event_id":e,**FI.espl_fit(*curve(e),fit),"sec":time.time()-s}
    except Exception as x: return {"event_id":e,"error":f"{type(x).__name__}: {x}"}
if __name__=="__main__":
    J=[]; I=[]
    for n in ("test4","test5","test6","binml","heavy_train","test9"):
        r=[x for x in map(json.loads,open(f"/tmp/vet/{n}.jsonl")) if "error" not in x and x["src"]!="tess"]; d,_,v=frame(r)
        for x,l in zip(r,v):
            if l==T.BOUND: J.append((x["event_id"],x["cut"]["fit"])); I.append(dict(event_id=x["event_id"],set=n,kind=x["kind"],src=x["src"],s=(x.get("info") or {}).get("s"),u0=(x.get("info") or {}).get("u0"),rho=(x.get("info") or {}).get("rho"),tE0=x["cut"]["fit"]["tE"],ex=x["cut"]["fit"]["chi2"]-x["cut"]["fit"]["dof"],dof=x["cut"]["fit"]["dof"]))
    I=pd.DataFrame(I).drop_duplicates("event_id"); K=[]
    for (sr,k),g in I.groupby(["src","kind"]): K.append(g if k in("single","bsource","free") else g.sample(min(len(g),600 if sr=="ml" else 120),random_state=1))
    I=pd.concat(K); J=[(e,f) for e,f in dict(J).items() if e in set(I.event_id)]; print(len(J),I.groupby(["src","kind"]).size().to_dict(),flush=True)
    import random; random.Random(0).shuffle(J); O=[]
    with mp.get_context("spawn").Pool(2,init) as p:
        for i,x in enumerate(p.imap_unordered(work,J),1):
            O.append(x)
            if i%200==0: print(i,len(J),flush=True); pd.DataFrame(O).to_pickle("/tmp/rt/fin_part.pkl")
    q=I.merge(pd.DataFrame(O),on="event_id"); q.to_pickle("/tmp/rt/findev.pkl"); print("BITTI",q.get("error",pd.Series(dtype=object)).notna().sum(),q.sec.median())
