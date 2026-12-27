"""2.0 geliştirme: tek modelin eğitim seçenekleri, yalnız eğitim (pool_a) olaylarında gruplu çapraz doğrulama ve dev13. test12/test13/rate13 açılmaz."""
import sys,os,json,warnings,time; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,xgboost as xgb
from sklearn.model_selection import GroupKFold
from astrai.wide import triage as T,vet as V,heavy as H,flare as F
import pyarrow.parquet as pq, hashlib
FE=list(dict.fromkeys([*T.FEATURES,*V.FEATURES,*F.NAMES,"delta_chi2","run"]))
num=lambda d:d.reindex(columns=FE).apply(pd.to_numeric,errors="coerce").astype(float)
def data():
    n=pd.read_pickle("/tmp/rt2/n13.pkl").assign(new=1); h=pd.read_parquet(H.TABLE).assign(new=0)
    z=pq.read_table(T.META,columns=["name","event_id"]).to_pandas(); z.index=["ev-"+hashlib.sha1(str(a).encode()).hexdigest()[:16] for a in z.name]
    n["group"]=[f"ml-{int(z.event_id[g])//50}" if s=="ml" else g for g,s in zip(n.group,n.src)]
    tr=pd.concat([n,h],ignore_index=True); return tr,z
def weights(tr,v):
    pos=tr.kind.isin(["planet","free"]).to_numpy(); ml=(tr.src=="ml").to_numpy(); close=((tr.kind=="planet")&(pd.to_numeric(tr.s,errors="coerce")<2.5)).to_numpy(); free=(tr.kind=="free").to_numpy(); u=np.ones(len(tr))
    if v.get("eski"): u[(tr.new==0).to_numpy()]=v["eski"]
    if v.get("yakin"): u[close&ml]*=v["yakin"]
    if v.get("yakinhep"): u[close]*=v["yakinhep"]
    if v.get("uc"):
        for d in(ml,~ml):
            for q in(close,free,pos&~close&~free):
                i=d&q
                if i.sum(): u[i]/=u[i].sum()
    w=np.zeros(len(tr))
    for d in(ml,~ml):
        for p in(pos,~pos): i=d&p; w[i]=u[i]/u[i].sum()*len(tr)/4
    return w
def new(seed=0,**k): return xgb.XGBClassifier(**{**dict(objective="multi:softprob",n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.7,min_child_weight=3,random_state=seed,n_jobs=2,verbosity=0),**k})
def target(tr,v):
    c=np.where(tr.kind=="planet",1,np.where(tr.kind=="free",2,0))
    if v.get("dort"): c=np.where((c==1)&(pd.to_numeric(tr.s,errors="coerce")<2.5),3,c)
    if v.get("sahte"): c=np.where(c==0,np.select([tr.kind.isin(["single","flat"]),tr.kind=="bstar",tr.kind=="bsource"],[0,3,4],5),c)
    return c
VAR={"temel":{},"yakin2":dict(yakin=2),"yakin3":dict(yakin=3),"uc":dict(uc=1),"dort":dict(dort=1),"eski03":dict(eski=.3),"eski0":dict(eski=1e-6),"sahte":dict(sahte=1),"sig":dict(m=dict(max_depth=4,n_estimators=1200)),"derin":dict(m=dict(max_depth=8,min_child_weight=8,colsample_bytree=.5))}
if __name__=="__main__":
    tr,z=data(); X=num(tr); print("ortak blok",len(set(tr.group[tr.new==1])&set(tr.group[tr.new==0])),len(tr),flush=True)
    folds=list(GroupKFold(4).split(X,groups=tr.group)); out="/tmp/rt2/v2dev.joblib"; R=joblib.load(out) if os.path.exists(out) else {}
    for k in (sys.argv[1:] or VAR):
        if k in R: continue
        v=VAR[k]; t0=time.time(); c=target(tr,v); w=weights(tr,v); P=np.zeros((len(tr),c.max()+1))
        for a,b in folds: P[b]=new(**v.get("m",{})).fit(X.iloc[a],c[a],sample_weight=w[a]).predict_proba(X.iloc[b])
        R[k]=P.astype("f4"); joblib.dump(R,out); print(k,round(time.time()-t0),"sn",flush=True)
    print("TAMAM",flush=True)
