"""1.3 geliştirme: gerçek gürültülü eğriler bir kez üretilir, hazırlık seçenekleri karşılaştırılır. make | rows VARYANT"""
import sys,os,json; sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,multiprocessing as mp,pickle,time
from pathlib import Path
from benchmark import aethra_compare as C, roman_noise as N
W=Path("/tmp/vet/dev13"); POOL="/tmp/vet/pool_a.npz"; B="/tmp/binml/repo"
def init(): C._init(str(W),POOL,B)
def make(j):
    k,e=j
    try:
        if not k.startswith("rg"):
            i=int(e.split("-")[1])
            for md in("G","K"):
                d=N.event(k,5_600_000+i,md)
                if d is None: return dict(e=e,k=k,err="yok")
                np.savez(W/"lc"/f"{e}_{'S' if md=='G' else md}.npz",t=d["t"],m=d["m"],e=d["e"])
            return dict(e=e,k=k,x=d["info"].get("anom"),s=d["info"].get("s"))
        c=np.load(f"/tmp/vet/end_test9/{e}.npz"); p=C._P["meta"].loc[e]; q=C.model(p,c)
        r=dict(e=e,k=k,x=q["x"],host=q["host"],chi=q["chi2r"],s=float(p.Planet_s) if p.Planet_s==p.Planet_s else None,cs=0)
        if q["chi2r"]>C.FIT or (k=="rgplanet" and q["x"]<=160): return r
        med=float(np.median(c["m"].astype(float))); sd=[13,int(e[3:11],16)]
        for md,z in(("S",np.random.default_rng(sd).standard_normal(len(c["t"]))),("K",C.real_z(med,c["t"],"K",sd))):
            f=q["flux"]+z*q["s"]; g=f>0; np.savez(W/"lc"/f"{e}_{md}.npz",t=c["t"][g],m=med-2.5*np.log10(f[g]),e=q["s"][g]/f[g]/.921034)
        return {**r,"use":True}
    except Exception as x: return dict(e=e,k=k,err=repr(x))
def rows(j):
    path,var=j
    import prep3; z=np.load(path); a=(z["t"],z["m"].astype(float),z["e"].astype(float)); info={}
    try:
        t,m,s,info=prep3.VAR[var](*a); r=C._row(t,m,s,event_id=Path(path).stem,kind="x",src="ml",group="g"); return {**r,"flare":C.flare_features(t,m,s),"run":C.longest_run(t,m,s),"info":info}
    except Exception as x: return {"event_id":Path(path).stem,"error":repr(x)}
def pr(fn,J,out,init_=None):
    with mp.get_context("spawn").Pool(2,init_) as p, open(out,"w") as f:
        for r in p.imap_unordered(fn,J,chunksize=4): f.write(json.dumps(r)+"\n")
if __name__=="__main__":
    if sys.argv[1]=="make":
        (W/"lc").mkdir(parents=True,exist_ok=True); dets=[f"wfi{i:02d}" for i in range(1,10) if i!=9]
        if not os.path.exists(POOL): print(N.pool(Path("/tmp/vet/roman11"),dets,Path(POOL)),flush=True)
        t=pd.read_csv("benchmark/microlens_targets_end.csv"); t=t[t.kind.isin(["planet","free"])]; t.to_csv(C.TARGETS,index=False)
        J=[("rg"+k,e) for k,e in zip(t.kind,t.event_id)]+[(k,f"{k}-{i}") for k,n in(("single",600),("bstar",250),("flat",300),("planet_wide",150)) for i in range(n)]
        pr(make,J,W/"make.jsonl",init); print("BITTI")
    else:
        v=sys.argv[2]; md=sys.argv[3]; s=time.time(); pr(rows,[(str(p),v) for p in sorted((W/"lc").glob(f"*_{md}.npz"))],W/f"rows_{md}_{v}.jsonl"); print(v,md,time.time()-s,"BITTI",flush=True)
