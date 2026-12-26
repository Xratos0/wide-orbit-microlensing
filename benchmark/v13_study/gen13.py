"""1.3 eğitim satırları: gerçek gürültülü (pool_a) olaylar, yeni hazırlıkla. python gen13.py liste.csv cikti.jsonl"""
import sys,os,json; sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,multiprocessing as mp
from pathlib import Path
from benchmark import aethra_compare as C, roman_noise as N, vet_binml_rows as R, heavy_rows as HR, flare_rows as FR, vet_sim as VS
import prep3
DIRS=[f"/tmp/vet/{d}" for d in("curves","test4","heavy_test5","heavy_train","flare_test6","strong_test7","bound_test10","new13")]
OFF=9_000_000
def init(lst):
    C.TARGETS=Path(lst); C._init("/tmp/vet",("/tmp/vet/pool_a.npz"),"/tmp/binml/repo"); N.SETS={k:1 for k in("flat","single","bstar","planet_wide","planet_close","planet_vwide","planet_heavy","eruptive","flare","lpv","bsource","tess")}
    R._lens=HR._lens; R.KINDS=(*R.N,"planet_heavy")
    st=(C.T.REPO/"benchmark/microlens_results/tess_flare_stars.txt").read_text().split(); st=[e for e in st if FR.star_side(e)=="tess_train"]
    d=next((d for d in DIRS if all(os.path.exists(f"{d}/{e}.npz") for e in st[:3])),None); FR._C.update(curves=Path(d) if d else None,stars={"tess_train":st},cache={})
    import VBMicrolensing; v=VBMicrolensing.VBMicrolensing(); v.RelTol=v.Tol=1e-3; C._P["vs"]=v; C._P["te"]=np.load(C.T.REPO/"benchmark/microlens_results/vet_te_pool.npy")
def tess(i):
    g2=R._B["g2"]; seed=[14,99,i]
    def hook(band,mag,rng,snr):
        n=len(mag)//6; return N.real_observe(float(np.median(mag)),np.minimum(np.arange(len(mag))//max(n,1),5),"K",seed)(band,mag,rng,snr)
    g2._observe_v2=hook
    try: return FR._tess(700_000+i,"tess_train")
    finally: g2._observe_v2=N._P["orig"]
def sim(kind,i):
    seed=[15,VS.KINDS.index(kind),i]
    def obs(rg,t,rel):
        base=rg.uniform(19.0,24.2); r=np.maximum(rel,1e-3); e=VS.error_of(base-2.5*np.log10(r)); z=C.real_z(base,t,"K",seed); f=r*(1+z*e*.921); ok=f>0
        return t[ok],base-2.5*np.log10(f[ok]),e[ok]*r[ok]/f[ok],e*.921*r
    o=VS.observe; VS.observe=obs
    try: return VS.draw(kind,np.random.default_rng([1313,VS.KINDS.index(kind),i]),C._P["te"],C._P["vs"])
    finally: VS.observe=o
def one(j):
    k,e,rep=j; name=f"r13-{k}-{e}-{rep}"
    try:
        info={}
        if e.startswith("ev-"):
            c=np.load(next(f"{d}/{e}.npz" for d in DIRS if os.path.exists(f"{d}/{e}.npz"))); p=C._P["meta"].loc[e]; q=C.model(p,c)
            if q["chi2r"]>C.FIT: return dict(event_id=name,skip="uyum")
            if k=="planet" and q["x"]<=C.VISIBLE: return dict(event_id=name,skip="gorunmez")
            med=float(np.median(c["m"].astype(float))); z=C.real_z(med,c["t"],"K",[14,int(e[3:11],16),rep]); f=q["flux"]+z*q["s"]; g=f>0
            a=(c["t"][g],med-2.5*np.log10(f[g]),q["s"][g]/f[g]/.921034); info=dict(x=q["x"],s=float(p.Planet_s)); src="ml"; grp=e
        else:
            i=int(e)
            if k=="tess": d=tess(i); src="tess"
            elif k.startswith("sim_"): d=sim(k[4:],i); src="sim"
            else: d=N.event(k,OFF+i,"K"); src="binml"
            if d is None: return dict(event_id=name,skip="cekilis")
            a=(d["t"],d["m"],d["e"]); info={x:y for x,y in d["info"].items() if isinstance(y,(int,float,bool,str))}; grp=info.get("star",name) if k=="tess" else name
        t,m,s,i2=prep3.x_(*a); r=C._row(t,m,s,event_id=name,kind=k,src=src,group=grp)
        return {**r,"flare":C.flare_features(t,m,s),"run":C.longest_run(t,m,s),"info":info,"prep":i2} if r else dict(event_id=name,skip="kisa")
    except Exception as x: return dict(event_id=name,error=repr(x)[:300])
if __name__=="__main__":
    lst,out=sys.argv[1:3]; J=[(k,str(e),int(r)) for k,e,r in json.load(open(lst+".jobs"))]
    done={json.loads(l)["event_id"] for l in open(out)} if os.path.exists(out) else set(); J=[j for j in J if f"r13-{j[0]}-{j[1]}-{j[2]}" not in done]
    with mp.get_context("spawn").Pool(2,init,(lst,)) as p, open(out,"a") as f:
        for n,r in enumerate(p.imap_unordered(one,J,chunksize=2),1):
            f.write(json.dumps(r)+"\n")
            if n%200==0: f.flush(); print(n,len(J),flush=True)
    print("BITTI",flush=True)
