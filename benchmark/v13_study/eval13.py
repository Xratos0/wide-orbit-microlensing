import sys,os,json,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,copy
import score13 as Q, fit13 as X; from astrai.wide import triage as T,vet as V,heavy as H,flare as F,strong as S
def ch(m,d):
    t=X.tiers(m["t"],d); a=t.copy(); t=V.apply(m["v"],d,t)[1]; b=t.copy(); t=H.apply(m["h"],d,t)[1]; t=F.apply(m["f"],d,t)[1]; return a,b,S.apply(t,d.delta_chi2.to_numpy(),d.run.to_numpy())
def data(md,v):
    r=[x for x in map(json.loads,open(f"/tmp/vet/dev13/rows_{md}_{v}.jsonl")) if "error" not in x]
    for x in r: x["info"]={}
    d=X.table(r).drop(columns=["x","s","raw","kind"]); d["e"]=[i.rsplit("_",1)[0] for i in d.event_id]; return d.set_index("e").join(Q.M[["k","x","s","host"]])
if __name__=="__main__":
    m=joblib.load(sys.argv[1]); R={}
    for md in("K","S"):
        d=data(md,"x"); joblib.dump(d,f"/tmp/rt2/dd_{md}.pkl")
        for n,(tt,bt,vt) in {"asil":(None,)*3,"t.90":(.90,None,None),"t.85":(.85,None,None),"t.80":(.80,None,None),"t.70":(.7,None,None),"t.80v.8":(.8,None,.8),"t.7v.8":(.7,None,.8),"t.7v.85":(.7,None,.85)}.items():
            c=copy.deepcopy(m); c["t"].threshold=tt or c["t"].threshold; c["v"].threshold=vt or c["v"].threshold; a,b,t=ch(c,d); R[f"{md} {n}"]=Q.summ(d.assign(t=t))
            if n in("asil","t.80"): 
                for k in("rgplanet","single","bstar","rgfree"): print(md,n,k,pd.Series(t[(d.k==k).to_numpy()&((d.s>=2.5).to_numpy()|(k!="rgplanet"))]).value_counts().to_dict())
    print(pd.DataFrame(R).round(3).T.to_string())
