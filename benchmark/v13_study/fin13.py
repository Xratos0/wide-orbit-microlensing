import sys,os,json,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,multiprocessing as mp; from benchmark import v13_blind_test as B, aethra_compare as A, roman_noise as N; import rate13 as Q
from astrai.wide import triage as T,finite as FI
def fin(j):
    ty,k,e,fit,name=j
    try:
        if ty=="t13": z=np.load(f"/tmp/vet/t13/lc/{name}.npz"); c=(z["t"],z["m"],z["e"])
        elif e.startswith("ev-"): c=B.curves(k,e)[0]["K"]
        else: d=B._tess(int(e)) if k=="tess" else N.event(k,Q.OFF+int(e),"K"); c=(d["t"],d["m"],d["e"])
        t,m,s,_=B.prep_b(*c); return name,bool(FI.is_finite_source(FI.espl_fit(t,m,s,fit))),""
    except Exception as x: return name,False,repr(x)[:150]
if __name__=="__main__":
    D=joblib.load("/tmp/rt2/fair13_tab.joblib"); J=[]
    r={x["event_id"]:x for x in map(json.loads,open("/tmp/vet/rate13/rows.jsonl")) if "cut" in x}; d=D["rate"]; J+=[("rate",r[i]["kind"],r[i]["e"],r[i]["cut"]["fit"],i) for i in d.event_id[d.C==T.BOUND]]
    r={x["event_id"]:x for x in map(json.loads,open("/tmp/vet/t13/make.jsonl")) if "cut" in x}; d=D["t13"]; q=(d.C==T.BOUND)&(d.md=="K")&d.raw.isin(["planet","free"]); J+=[("t13",r[i]["kind"],r[i]["e"],r[i]["cut"]["fit"],i) for i in d.event_id[q]]
    print(len(J),flush=True)
    with mp.get_context("spawn").Pool(2,Q.init) as p: o=[]; [ (o.append(x),(print(len(o),flush=True) if len(o)%50==0 else None)) for x in p.imap_unordered(fin,J)]
    json.dump(o,open("/tmp/rt2/fin13.json","w")); print("hata",sum(bool(x[2]) for x in o),[x for x in o if x[2]][:2],"SONLU",sum(x[1] for x in o)); print("TAMAM",flush=True)
