"""Eğitim gezegenlerinde ana yıldızın Δχ²'si (aethra_compare.host ile aynı tanım)."""
import sys,os,json; sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,multiprocessing as mp; from pathlib import Path
DIRS=[f"/tmp/vet/{d}" for d in("curves","test4","heavy_test5","heavy_train","flare_test6","strong_test7","bound_test10","new13")]
def init():
    global B,M; from benchmark import v13_blind_test as B; import VBMicrolensing,pyarrow.parquet as pq,hashlib; from astrai.wide import triage as T
    v=VBMicrolensing.VBMicrolensing(); v.RelTol,v.Tol=1e-3,1e-2; B._P["v"]=v; z=pq.read_table(T.META,columns=B.COLS).to_pandas(); z.index=["ev-"+hashlib.sha1(str(n).encode()).hexdigest()[:16] for n in z.name]; M=z
def one(e):
    try:
        c=np.load(next(f"{d}/{e}.npz" for d in DIRS if os.path.exists(f"{d}/{e}.npz"))); p=M.loc[e]; m=c["m"].astype(float); s=10**(-.4*(m-np.median(m)))*c["e"].astype(float)*.921034
        a,h=B.truth(p,c["t"],B._P["v"]); return e,float((((h-1)*p.fs_F146/s)[np.abs((a-h)*p.fs_F146/s)<1]**2).sum())
    except Exception as x: return e,None
if __name__=="__main__":
    n=pd.read_pickle("/tmp/rt2/n13.pkl"); E=sorted(set(n.group[(n.src=="ml")&(n.kind=="planet")]))
    with mp.get_context("spawn").Pool(2,init) as p: r=dict(p.imap_unordered(one,E,chunksize=16))
    json.dump(r,open("/tmp/rt2/host20.json","w")); v=pd.Series(r,dtype=float); print(len(r),"eksik",v.isna().sum(),"görünür",(v>160).mean(),flush=True)
