import sys,os,json,warnings,time; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,xgboost as xgb; import fit13 as X; from astrai.wide import triage as T,vet as V,heavy as H,flare as F,v1_3 as W; from benchmark import v13_blind_test as B, aethra_compare as A
from benchmark.lensfit_blind_test import rate
FE=list(dict.fromkeys([*T.FEATURES,*V.FEATURES,*F.NAMES,"delta_chi2","run"]))
num=lambda d:d.reindex(columns=FE).apply(pd.to_numeric,errors="coerce").astype(float)
MP="/tmp/rt2/fair13.joblib"
if not os.path.exists(MP):
    n=pd.read_pickle("/tmp/rt2/n13.pkl"); h=pd.read_parquet(H.TABLE); tr=pd.concat([n,h],ignore_index=True); cl=np.where(tr.kind=="planet",1,np.where(tr.kind=="free",2,0)); dom=np.where(tr.src=="ml","ml","other"); w=np.ones(len(tr))
    for q in("ml","other"):   # her simülatörde gezegen ve sahte toplam ağırlığı eşit
        for p in(0,1): i=(dom==q)&((cl>0)==bool(p)); w[i]=len(tr)/4/i.sum()
    XT=num(tr); M=[xgb.XGBClassifier(objective="multi:softprob",n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.7,min_child_weight=3,random_state=s,n_jobs=2,verbosity=0).fit(XT,cl,sample_weight=w) for s in range(2)]; joblib.dump(M,MP); print("eğitildi",flush=True)
M=joblib.load(MP); M0=[joblib.load("/tmp/rt2/base13_s0.joblib")]
while "BITTI" not in open("/tmp/vet/rate13/log").read()[-300:]: time.sleep(10)
def tab(rows,md=None):
    for r in rows: r.setdefault("info",{})
    d=X.table(rows); d["C"]=W.tiers(d,d.run); ok=T.measurable(d.delta_chi2,d.n_event_points); x=num(d)
    for k,ms in(("adil",M),("ham",M0)):
        q=sum(m.predict_proba(x) for m in ms)/len(ms); d["p_"+k]=(1-q[:,0])*ok; d["b_"+k]=q[:,1]/(q[:,1]+q[:,2]+1e-9)
    d["host"]=[r["info"].get("host",np.nan) for r in rows]; d["e"]=[r.get("e",r["event_id"]) for r in rows]; d["md"]=[r.get("md","K") for r in rows]; return d
L=lambda p:[r for r in map(json.loads,open(p)) if "cut" in r]
D={"rate":tab(L("/tmp/vet/rate13/rows.jsonl")),"dev":tab(L("/tmp/vet/dev13/rows_K_x.jsonl")),"var":tab(L("/tmp/rt2/var13.jsonl")),"t12":tab([r for r in L("/tmp/vet/t12/test12.jsonl") if r["ver"]=="b"]),"t13":tab(L("/tmp/vet/t13/make.jsonl"))}
for k,p in(("t12",B.TARGETS),("t13",A.TARGETS)): D[k]["S"]=D[k].e.map(pd.read_csv(p).set_index("event_id").s)
joblib.dump(D,"/tmp/rt2/fair13_tab.joblib"); print("TAMAM",flush=True)
