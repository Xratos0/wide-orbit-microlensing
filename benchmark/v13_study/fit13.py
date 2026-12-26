"""1.3: triage, vet, heavy, flare modellerini eski tablo + gerçek gürültülü satırlarla yeniden eğitir."""
import sys,os,json,warnings,glob; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,xgboost as xgb
from sklearn.model_selection import GroupKFold
from astrai.wide import triage as T,vet as V,heavy as H,flare as F,strong as S
from astrai.microlens import classify; from astrai.microlens.vetting import MLStatus
K={"planet_wide":"planet","planet_close":"planet","planet_heavy":"planet","sim_cv":"cv","sim_bsource":"bsource","sim_bstar":"bstar","single_ml":"single","tess":"flare"}
def table(rows):
    d=T._table([{"event_id":r["event_id"],"split":"x","truth_cls":"single_lens","group":r["group"],"error":None,"feat_version":2,"cuts":{"full":r["cut"]}} for r in rows],classify.load())
    d=pd.concat([d,pd.DataFrame([r["shape"] for r in rows]),pd.DataFrame([r["flare"] for r in rows])],axis=1)
    d["raw"]=[r["kind"] for r in rows]; d["kind"]=d.raw.replace(K); d["src"]=[r["src"] for r in rows]; d["run"]=[r["run"] for r in rows]; d["an"]=[r["info"].get("anomalous") for r in rows]; d["x"]=[r["info"].get("x",np.nan) for r in rows]; d["s"]=[r["info"].get("s",np.nan) for r in rows]; return d
def oof(new,X,y,w,g,n=5):
    p=np.zeros(len(y))
    for a,b in GroupKFold(n).split(X,y,g): p[b]=new().fit(X.iloc[a],y[a],sample_weight=None if w is None else w[a]).predict_proba(X.iloc[b])[:,1]
    return p
def triage(old,src,N_,wn=1.):
    tr=old[old.split=="train"].reset_index(drop=True); n=N_[~N_.kind.isin(["bstar","flat"])].copy(); n["kind"]=n.kind.replace({"single":"stellar","cv":"variable","eruptive":"variable","lpv":"variable","flare":"variable","bsource":"source"}); n["new"]=1
    j=pd.concat([tr,src,n],ignore_index=True); j["new"]=j.new.fillna(0); y=j.kind.isin(["planet","free"]).to_numpy(int); w=np.where(j.kind=="source",T.SOURCE_WEIGHT,1.)*np.where(j.new==1,wn,1.); X=j[T.FEATURES].astype(float); p=oof(T._new_clf,X,y,w,j.group)
    th=[T.pick_threshold(p[q],j.kind[q],j.ok[q]) for q in((j.new==0).to_numpy(),(j.new==1).to_numpy())]; known=((j.status_full==MLStatus.ANOMALY.tr)&(j.kind=="planet")).to_numpy(); bt=[float(np.quantile(p[known&(j.new==v).to_numpy()],T.BOUND_LOSS)) for v in(0,1)]; print("triage eşik eski/yeni",th,"ikinci kapı",bt)
    m=T.WideModel(T._new_clf().fit(X,y,sample_weight=w),max(th),min(bt),list(T.FEATURES)); return m,dict(zip(j.event_id[j.new==1],p[(j.new==1).to_numpy()]))
def tiers(m,d,p=None):
    p=m.clf.predict_proba(d[m.features].astype(float))[:,1] if p is None else p; return np.array([T.tier(s,v,m.threshold,m.bound_threshold,o,x) for s,v,o,x in zip(d.status_full,p,T.measurable(d.delta_chi2,d.n_event_points),d.planet_vs_source)],object)
def main(out,wn=1.):
    raw=[json.loads(l) for l in open("/tmp/rt2/train13.jsonl")]; raw=[r for r in raw if "cut" in r]; n=table(raw); print("yeni satır",len(n),n.kind.value_counts().to_dict())
    c="/tmp/rt2/old_tri.pkl"
    if os.path.exists(c): old,src=joblib.load(c)
    else: old,src=T.load_tables(T.ROWS,T.META,T.BINARY_SOURCE); joblib.dump((old,src),c)
    tm,po=triage(old,src,n,wn); pn=np.array([po.get(e,np.nan) for e in n.event_id]); q=np.isnan(pn); pn[q]=tm.clf.predict_proba(n[q][tm.features].astype(float))[:,1]; tn=tiers(tm,n,pn); n["cand"]=np.isin(tn,T.CANDIDATES)
    vo=pd.read_parquet(V.TABLE); print("vet eski",vo.kind.value_counts().to_dict(),[c for c in vo if c not in V.FEATURES]); 
    if set(["status_full","planet_vs_source","delta_chi2"])<=set(vo): vo["cand"]=np.isin(tiers(tm,vo),T.CANDIDATES)
    vn=n[~n.kind.isin(["lpv","eruptive","flare","flat"])]; vn=vn[(vn.kind!="bstar")|(vn.an!=False)]; vn=vn[(vn.kind!="single")|vn.src.isin(["ml","binml"])]
    j=pd.concat([vo.assign(new=0),vn.assign(new=1)],ignore_index=True); y=j.kind.isin(["planet","free"]).to_numpy(); w=np.where(j.cand.astype(bool),j.kind.map(V.WEIGHTS).fillna(1.),1.); X=j[V.FEATURES].astype(float); p=oof(V._new,X,y,w,j.group)
    ref=j.cand.to_numpy(bool)&y&(j.src=="ml").to_numpy(); ths=[float(np.quantile(p[ref&(j.new==v).to_numpy()],1-V.KEEP)) for v in(0,1)]; print("vet eşik eski/yeni",ths); vm=V.VetModel(V._new().fit(X,y,sample_weight=w),min(ths),list(V.FEATURES))
    vp=dict(zip(j.event_id[j.new==1],p[(j.new==1).to_numpy()])); pv=np.array([vp.get(e,np.nan) for e in n.event_id]); q=np.isnan(pv); pv[q]=vm.clf.predict_proba(n[q][V.FEATURES].astype(float))[:,1]
    t2=tn.copy(); t2[np.isin(tn,T.CANDIDATES)&(pv<vm.threshold)]=V.REJECTED; n["final_cand"]=np.isin(t2,T.CANDIDATES)
    ho=pd.read_parquet(H.TABLE); print("heavy eski",ho.groupby("src").kind.value_counts().to_dict(),[c for c in ho if c not in V.FEATURES])
    hn=n[(n.kind!="bstar")|(n.an==True)]; hn=hn[hn.kind!="flat"]; hn=hn.assign(src="r_"+hn.src); j=pd.concat([ho,hn],ignore_index=True); hm=H.fit_model(j); print("heavy eşik",hm.threshold)
    fo=pd.read_parquet(F.TABLE); print("flare eski",fo.groupby("src").kind.value_counts().to_dict(),[c for c in fo if c not in F.NAMES])
    fn=n[n.final_cand|(n.kind=="flare")].copy(); fn["is_flare"]=fn.kind=="flare"; j=pd.concat([fo,fn],ignore_index=True); fm=F.fit_model(j); print("flare eşik",fm.threshold)
    joblib.dump(dict(t=tm,v=vm,h=hm,f=fm),out); n.to_pickle("/tmp/rt2/n13.pkl")
if __name__=="__main__": main(sys.argv[1],float(sys.argv[2]) if len(sys.argv)>2 else 1.)
