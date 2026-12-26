import sys,os,json; sys.path.insert(0,"/tmp/run4"); os.chdir("/tmp/run4")
import numpy as np,pandas as pd,multiprocessing as mp
from pathlib import Path
from benchmark import aethra_compare as C
from benchmark.roman_noise import MAG
W=Path("/tmp/vet/dev12")
def init(*a): C._init(*a)
def one(e):
    c=np.load(W/"curves"/f"{e}.npz"); q=C.model(C._P["meta"].loc[e],c); med=float(np.median(c["m"].astype(float))); n=len(c["t"]); out=[]
    r=np.random.default_rng(int(e[3:11],16)); zk=C.real_z(med,c["t"],"K",[12,int(e[3:11],16)]); own=1.4826*np.median(np.abs(zk-np.median(zk)))
    Z={"S":r.standard_normal(n),"K":zk,"K1":zk/own,"SK":r.standard_normal(n)*own}   # S: Gauss; K1: yıldızın kendi saçılmasına bölünmüş; SK: Gauss ama yıldızın saçılması kadar büyük
    for k,z in Z.items():
        f=q["flux"]+z*q["s"]; g=f>0; t,m,s=c["t"][g],med-2.5*np.log10(f[g]),q["s"][g]/f[g]/.921034; info={}
        for p in ("","p"):
            a=(t,m,s)
            if p: *a,info=C.prepare(t,m,s)
            try:
                x=C._row(*a,event_id=f"{e}_{k}{p}",kind="x",src="ml",group=e); out.append({**x,"flare":C.flare_features(*a),"run":C.longest_run(*a),"k":k+p,"own":own,"x":q["x"],"host":q["host"],"med":med,"base_s":float(np.median(q["s"])),**info})
            except Exception as ex: out.append({"event_id":f"{e}_{k}{p}","error":repr(ex)})
    return out
if __name__=="__main__":
    d=pd.read_pickle("/tmp/rt2/dev12.pkl"); E=list(d.index[(d.kind=="planet")&d.use&(d.x>160)])
    with mp.get_context("spawn").Pool(2,init,(str(W),"/tmp/vet/roman11/pool.npz","/tmp/binml/repo")) as p: R=[y for r in p.imap_unordered(one,E) for y in r]
    bad=[r for r in R if "error" in r]; R=[r for r in R if "error" not in r]; print("hata",len(bad),bad[:2])
    f,t=C.chain(R); T=C.T; o=pd.DataFrame({k:[r.get(k) for r in R] for k in("event_id","k","own","x","host","med","base_s","hata_olcegi","atilan")}); o["t"]=np.asarray(t,object); o["dc"]=f.delta_chi2.to_numpy()
    o["ok"]=o.t.isin([*T.CANDIDATES,"AĞIR YOLDAŞ ADAYI"]); o["e"]=o.event_id.str.rsplit("_",n=1).str[0]; o.to_pickle("/tmp/rt2/diag12.pkl")
    print(o.groupby("k").ok.agg(["sum","size","mean"]).round(3)); print(o[o.k=="K"][["own","x","host","med","base_s"]].describe().round(3).to_string()); print(o.groupby("k")[["dc","hata_olcegi","atilan"]].median().round(2))
    o["xb"]=pd.cut(o.x/np.where(o.k.str.startswith(("K1","S"))&~o.k.str.startswith("SK"),1,o.own**2),[0,160,500,2000,1e9]); print(o.pivot_table(index="xb",columns="k",values="ok",aggfunc=["mean","size"]).round(2).to_string())
    print(o[o.k.isin(["S","K1p","Kp"])].groupby("k").t.value_counts().to_string()); open("/tmp/rt2/diag12.done","w").write("1")
