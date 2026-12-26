# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir.
"""Geliştirme (deneme dedektörü): uç noktaların etkisi. F: bayraklı noktalar ve bozuk pozlar atılmış havuz; c: tek nokta temizliği."""
import os,sys,json,time; os.environ["OPENBLAS_NUM_THREADS"]="1"; sys.path.insert(0,"/tmp/run4"); os.chdir("/tmp/run4")
import numpy as np,pandas as pd,multiprocessing as mp
from pathlib import Path
import benchmark.roman_noise as N
from benchmark import vet_binml_rows as R
MODES=["G","Gp","K","Kp","F","Fp"]; n=int(sys.argv[2]) if len(sys.argv)>2 else 60
def clean(t,m,e,k=5.0):
    """Komşularından (iki yandan ikişer nokta) k sigmadan fazla ayrılan, en yakın iki komşusu da ona eşlik etmeyen nokta atılır."""
    f=10**(-.4*(m-np.median(m))); s=np.maximum(f*e*.921034,1e-9); keep=np.ones(len(t),bool)
    P=np.full((4,len(t)),np.nan)
    for j,d in enumerate((-2,-1,1,2)):
        i=np.arange(len(t))+d; g=(i>=0)&(i<len(t)); g[g]=np.abs(t[i[g]]-t[g])<.1; P[j,g]=f[i[g]]
    c=np.nanmedian(P,0); z=(f-c)/s; near=P[1:3]
    alone=~(np.nanmax(np.abs(near-f)/s*0+((near-c)/s*np.sign(z)>2.5),0)>0)
    return ~((np.abs(z)>k)&alone&np.isfinite(c))
def init(p1,p2):
    N._init("/tmp/binml/repo",p1); N._A=dict(N._P); d=np.load(p2); N._B2={**N._P,**{k:d[k] for k in d.files}}; N._B2["by"]={g:np.unique(d["star"][d["mbin"]==g]) for g in np.unique(d["mbin"])}; u,i,c=np.unique(d["star"],return_index=True,return_counts=True); N._B2["of"]={s:np.arange(a,a+b) for s,a,b in zip(u,i,c)}
def ev(kind,i,mode):
    b=mode[0]; N._P.clear(); N._P.update(N._B2 if b=="F" else N._A); d=N.event(kind,i,"G" if b=="G" else "K")
    if d and mode.endswith("p"):
        from astrai.wide.prepare import prepare
        a,b_,c,q=prepare(d["t"],d["m"],d["e"]); d={**d,"t":a,"m":b_,"e":c,"info":{**d["info"],**q}}
    return d
def work(j):
    kind,i,mode=j; nm=f"v-{kind}-{i}-{mode}"
    try:
        d=ev(*j); r=N._row(d["t"],d["m"],d["e"],event_id=nm,kind=kind,src="binml",group=nm); return {**r,"mode":mode,"no":i,"info":d["info"],"flare":N.flare_features(d["t"],d["m"],d["e"]),"run":N.longest_run(d["t"],d["m"],d["e"])}
    except Exception as x: return {"event_id":nm,"kind":kind,"mode":mode,"error":repr(x)}
def fpool(out):
    """Aynı havuz, yalnız bayraksız noktalar ve sağlam pozlarla."""
    import math; det=N.PILOT; fold=Path("/tmp/vet/pilot")/det; rd=pd.read_parquet; cols=N.COLS+["image_flags"]
    def rf(p,**k): c=rd(p,columns=cols); c.loc[c.image_flags!=0,["aper04_flux"]]=np.nan; return c
    N.pd.read_parquet=rf; cs=N.curves
    def cur(folder,dt):
        L=cs(folder,dt)
        for c in L:
            m=np.nanmedian(c["f"],0); z=(c["f"]-m)/c["e"]; r=1.4826*np.nanmedian(np.abs(z),0); s=np.isfinite(z).mean(0)>.4; bad=np.nanmean(np.abs(z[:,s]/r[s])>5,1)>.02; print("bozuk poz",bad.sum(),"/",len(bad)); c["f"],c["e"]=c["f"][~bad],c["e"][~bad]
        return L
    N.curves=cur; src=Path(N.__file__).read_text(); 
    import types; m=types.ModuleType("np2"); s2=src.replace("(cov > 0.8)","(cov > 0.4)").replace("s = (cov > 0.9)","s = (cov > 0.6)"); g={"__name__":"x","__file__":N.__file__}; exec(compile(s2,"rn","exec"),g); g["pd"].read_parquet=rf; oc=g["curves"]; N_cur=cs
    def cur2(folder,dt):
        L=oc(folder,dt)
        for c in L:
            mm=np.nanmedian(c["f"],0); z=(c["f"]-mm)/c["e"]; r=1.4826*np.nanmedian(np.abs(z),0); s=np.isfinite(z).mean(0)>.4; bad=np.nanmean(np.abs(z[:,s]/r[s])>5,1)>.02; print("bozuk poz",bad.sum(),"/",len(bad)); c["f"],c["e"]=c["f"][~bad],c["e"][~bad]
        return L
    g["curves"]=cur2; print(g["pool"](Path("/tmp/vet/pilot"),[det],out)); pd.read_parquet=rd
if __name__=="__main__":
    A,Bp="/tmp/vet/pilot/pool.npz","/tmp/rt2/poolF.npz"
    if not os.path.exists(Bp): fpool(Bp)
    for p in (A,Bp):
        d=np.load(p); z=d["z"]; k=np.repeat(d["scale"],np.diff(d["start"])); u=np.abs(z/k); print(p,"nokta",len(z),"std",round(float((z/k).std()),2),{x:float((u>x).mean().round(6)) for x in (5,10,30,100)},"en büyük",round(float(u.max())))
    from benchmark.bound_test import chain; out=sys.argv[1]
    J=[(k,5_500_000+i,m) for k in N.SETS for i in range(n) for m in MODES]
    with mp.get_context("fork").Pool(2,init,(A,Bp)) as p: rows=list(p.imap_unordered(work,J,chunksize=2))
    json.dump(rows,open(out,"w")); bad=[r for r in rows if "error" in r]; print("hata",len(bad),bad[:2]); rows=[r for r in rows if "error" not in r]
    d,t=chain(rows); t=np.asarray(t,object); x=pd.DataFrame(dict(kind=[r["kind"] for r in rows],mode=[r["mode"] for r in rows],aday=np.isin(t,N.T.CANDIDATES),genis=np.isin(t,(*N.T.CANDIDATES,N.H.HEAVY)),atilan=[r["info"].get("atilan",0) for r in rows]))
    print(x.groupby(["kind","mode"])[["aday","genis","atilan"]].mean().round(3).unstack().to_string())
