"""1.3'ün sınıf başına yanlış aday oranları için ek olaylar (test sonrası, ölçütsüz). python rate13.py"""
import sys,os,json,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"/tmp/run4"); os.chdir("/tmp/run4")
import numpy as np,pandas as pd,multiprocessing as mp; from pathlib import Path; from benchmark import v13_blind_test as B, roman_noise as N
W=Path("/tmp/vet/rate13"); OFF=12_000_000; SETS={"single":4000,"bstar":2500,"bsource":1500,"flare":2000,"tess":1500}; OUT=W/"rows.jsonl"
def init():
    B.TARGETS=W/"t.csv"; B.SETS=SETS; B.OFFSET=OFF; B._init(str(W),"/tmp/vet/pool_b.npz","/tmp/binml/repo")
def work(j):
    k,e=j; n=f"{k}_{e}"
    try:
        if e.startswith("ev-"):
            cs,info=B.curves(k,e)
            if "K" not in cs: return dict(event_id=n,kind=k,e=e,skip=True,info=info)
            c=cs["K"]
        else:
            i=int(e); d=B._tess(i) if k=="tess" else N.event(k,OFF+i,"K")
            if d is None: return dict(event_id=n,kind=k,e=e,skip=True)
            c=(d["t"],d["m"],d["e"]); info={a:(b.item() if hasattr(b,"item") else b) for a,b in d["info"].items() if isinstance(b,(int,float,bool,str,np.generic))}
        t,m,s,p=B.prep_b(*c); r=B._row(t,m,s,event_id=n,kind=k,src="ml" if e.startswith("ev-") else "binml",group=e); r={**r,"e":e,"info":info,"flare":B.flare_features(t,m,s),"run":B.longest_run(t,m,s)}
        return r
    except Exception as x: return dict(event_id=n,kind=k,e=e,error=repr(x)[:200])
if __name__=="__main__":
    (W/"curves").mkdir(parents=True,exist_ok=True); t=pd.read_csv("benchmark/microlens_targets_end.csv"); t=t[t.kind=="single"]; t.to_csv(W/"t.csv",index=False)
    for e in t.event_id:
        q=W/"curves"/f"{e}.npz"
        if not q.exists(): os.symlink(f"/tmp/vet/end_test9/{e}.npz",q)
    for e in B.STARS.read_text().split():
        q=W/"curves"/f"{e}.npz"
        if not q.exists() and os.path.exists(f"/tmp/vet/curves/{e}.npz"): os.symlink(f"/tmp/vet/curves/{e}.npz",q)
    J=[("single",e) for e in t.event_id]+[(k,str(i)) for k,m in SETS.items() for i in range(m)]; done={(r["kind"],r["e"]) for r in map(json.loads,open(OUT))} if OUT.exists() else set(); J=[J[i] for i in np.random.default_rng(1).permutation(len(J)) if J[i] not in done]
    with mp.get_context("spawn").Pool(2,init) as p, open(OUT,"a") as f:
        for i,r in enumerate(p.imap_unordered(work,J,chunksize=4),1):
            f.write(json.dumps(r)+"\n")
            if i%500==0: f.flush(); print(i,len(J),flush=True)
    print("BITTI",flush=True)
