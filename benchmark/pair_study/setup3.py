# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuçlar: docs/arastirma/2026-12-26-cift-kaynak-incelemesi.md
import sys,os,glob,hashlib,json,math,time,itertools,warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/tmp/run4"); os.chdir("/tmp/run4")
import numpy as np, pandas as pd, pyarrow.parquet as pq, joblib, VBMicrolensing
from astrai.wide import triage as T, vet as V, heavy as H, flare as F, strong as S
from benchmark.vet_blind_test import frame
Z=pq.read_table(T.META,columns=["name","event_id","sim_label","final_weight","Lens_Mass","ObsGroup_0_chi2","t0lens1","tE_ref","tE_helio","u0lens1","rho","alpha","piE","fs_F146","fs2_F146","Source_Is_Binary","Source2_s","Source2_alpha","Source2_rho","Planet_q","Planet_s"]).to_pandas()
Z.index=["ev-"+hashlib.sha1(str(n).encode()).hexdigest()[:16] for n in Z.name]; Z["cs"]=Z.Source_Is_Binary.fillna(0)>0
side=lambda g:int(hashlib.sha1(f"vet:{g}".encode()).hexdigest(),16)%2
s4=side(pd.read_csv("benchmark/microlens_targets_test4.csv").rgespit_event_id.iloc[0]//50); Z["side"]=(Z.event_id//50).map(side)
used=set()
for f in glob.glob("benchmark/*.csv")+glob.glob("benchmark/microlens_results/*.csv"):
    x=pd.read_csv(f)
    if "event_id" in x: used|=set(x.event_id)
for f in glob.glob("benchmark/microlens_results/*.parquet"):
    x=pd.read_parquet(f); used|=set(x.event_id) if "event_id" in x else set()
for f in glob.glob("benchmark/microlens_results/*.jsonl")+glob.glob("/tmp/vet/*.jsonl"): used|={json.loads(l)["event_id"] for l in open(f)}
def load(e):
    for q in ("/tmp/vet/v3_train","/tmp/vet/end_test9","/tmp/vet/curves","/tmp/vet/test4","/tmp/vet/heavy_test5","/tmp/vet/heavy_train","/tmp/vet/flare_test6","/tmp/vet/v3_test"):
        if os.path.exists(f"{q}/{e}.npz"):
            z=np.load(f"{q}/{e}.npz"); m=z["m"].astype(float); f=10**(-.4*(m-np.median(m))); return z["t"],f,f*z["e"].astype(float)*.921034
def A(t,t0,u0,tE): u2=u0*u0+((t-t0)/tE)**2; return (u2+2)/np.sqrt(u2*(u2+4))
def lin(f,s,cols):
    X_=np.c_[np.ones(len(f)),*cols]/s[:,None]; c,*_=np.linalg.lstsq(X_,f/s,rcond=None); return float(((f/s-X_@c)**2).sum()),c
vb=VBMicrolensing.VBMicrolensing(); vb.RelTol,vb.Tol=1e-3,1e-2
def Abin(t,z,cm=1,s_=None):
    s,q=z.Planet_s,z.Planet_q; a=math.radians(z.alpha)+math.pi; d=q/(1+q)*s*cm; te=z.tE_helio
    return np.array(vb.BinaryLightCurve([math.log(s),math.log(q),z.u0lens1+d*math.sin(a),a,math.log(max(z.rho,1e-4)),math.log(te),z.t0lens1-2450000+d*math.cos(a)*te],t)[0])
