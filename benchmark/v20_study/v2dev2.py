"""2.0 geliştirme, 2. tur: eski sınıflandırıcının (microlens_xgb) ve 1.2 triage'ın puanları öznitelik olarak; ayrıca dev13 üstünde ölçüm."""
import sys,os,json,warnings,time; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,v2dev as D
from sklearn.model_selection import GroupKFold
from astrai.wide import triage as T; from astrai.microlens import classify
BP=["b0","b1","b2","b3"]
def extra(d):
    X=d.reindex(columns=T.FEATURES).apply(pd.to_numeric,errors="coerce").astype(float); b=classify.predict_proba(classify.load(),X); m=joblib.load(T.MODEL); o=pd.DataFrame(b.to_numpy(),columns=BP,index=d.index); o["tri"]=m.clf.predict_proba(X[m.features])[:,1]; return o
VAR={"temel":([],{}),"eski":(BP,{}),"eski+tri":([*BP,"tri"],{}),"tri":(["tri"],{}),"sahte":([],dict(sahte=1)),"sahte+eski+tri":([*BP,"tri"],dict(sahte=1))}
if __name__=="__main__":
    tr,z=D.data(); X0=pd.concat([D.num(tr),extra(tr)],axis=1); folds=list(GroupKFold(4).split(X0,groups=tr.group)); dv=joblib.load("/tmp/rt2/fair13_tab.joblib")["dev"]; V0=pd.concat([D.num(dv),extra(dv)],axis=1); va=joblib.load("/tmp/rt2/fair13_tab.joblib")["var"]; A0=pd.concat([D.num(va),extra(va)],axis=1); print(X0[["b0","b1","b2","b3","tri"]].corrwith(pd.Series(tr.kind.isin(["planet","free"]).astype(float))).round(2).to_dict(),flush=True)
    R={}
    for k,(ex,v) in VAR.items():
        t0=time.time(); c=D.target(tr,v); w=D.weights(tr,v); f=[*D.FE,*ex]; P=np.zeros((len(tr),c.max()+1)); 
        for a,b in folds: P[b]=D.new().fit(X0[f].iloc[a],c[a],sample_weight=w[a]).predict_proba(X0[f].iloc[b])
        m=D.new().fit(X0[f],c,sample_weight=w); R[k]=dict(oof=P,dev=m.predict_proba(V0[f]),var=m.predict_proba(A0[f])); joblib.dump(R,"/tmp/rt2/v2dev2.joblib"); print(k,round(time.time()-t0),flush=True)
    print("TAMAM",flush=True)
