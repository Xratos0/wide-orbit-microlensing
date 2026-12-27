import sys,os,json,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,xgboost as xgb; import fit13 as X; from astrai.wide import triage as T,vet as V,heavy as H,flare as F,v1_3 as W; from benchmark import v13_blind_test as B, aethra_compare as A
from benchmark.lensfit_blind_test import rate
FE=list(dict.fromkeys([*T.FEATURES,*V.FEATURES,*F.NAMES,"delta_chi2","run"])); TH=.838284
n=pd.read_pickle("/tmp/rt2/n13.pkl"); h=pd.read_parquet(H.TABLE); tr=pd.concat([n,h],ignore_index=True)
num=lambda d:d.reindex(columns=FE).apply(pd.to_numeric,errors="coerce").astype(float)
print("eğitimde tür x kaynak\n",pd.crosstab(tr.kind,tr.src).to_string(),flush=True)
new=lambda s,ob="multi:softprob":xgb.XGBClassifier(objective=ob,n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.7,min_child_weight=3,random_state=s,n_jobs=2,verbosity=0)
cl=np.where(tr.kind=="planet",1,np.where(tr.kind=="free",2,0)); XT=num(tr); m=new(0).fit(XT,cl); joblib.dump(m,"/tmp/rt2/base13_s0.joblib")
def tab(rows):
    for r in rows: r.setdefault("info",{})
    d=X.table(rows); d["C"]=W.tiers(d,d.run); d["p"]=(1-m.predict_proba(num(d))[:,0])*T.measurable(d.delta_chi2,d.n_event_points); q=m.predict_proba(num(d)); d["pb"]=q[:,1]/(q[:,1]+q[:,2]+1e-9); d["host"]=[r["info"].get("host",np.nan) for r in rows]; return d
def say(n_,d): print(f"{n_}: n={len(d)} zincir {rate(d.C.isin(T.CANDIDATES))[2:]} tek model {rate(d.p>TH)[2:]} | BAĞLI zincir {(d.C==T.BOUND).mean():.3f} tek {((d.p>TH)&(d.pb>.69)).mean():.3f}",flush=True)
R=[r for r in map(json.loads,(l for l in open("/tmp/vet/rate13/rows.jsonl") if l.endswith("\n"))) if "cut" in r]; d=tab(R); g=d.src=="ml"
say("RGES tek mercek (gerçek gürültü)",d[g&(d.raw=="single")]); [say("BinML "+k,d[~g&(d.raw==k)]) for k in("single","bstar","bsource","flare","tess")]
v=[r for r in map(json.loads,open("/tmp/vet/dev13/rows_K_x.jsonl")) if "cut" in r]; e=tab(v); say("BinML geniş gezegen (dev)",e[e.raw=="planet_wide"]) if (e.raw=="planet_wide").any() else print(e.raw.value_counts())
t=[r for r in map(json.loads,open("/tmp/vet/t13/make.jsonl")) if "cut" in r]; z=tab(t); z["md"]=[r["md"] for r in t]; s=pd.read_csv(A.TARGETS).set_index("event_id").s; z["S"]=[s.get(r["e"],np.nan) for r in t]; w=(z.raw=="planet")&(z.S>=2.5)
for md in("K","O"):
    q=z.md==md; say(md+" RGES geniş, yıldız görünür",z[q&w&(z.host>160)]); say(md+" RGES geniş, yıldız görünmez",z[q&w&(z.host<=160)]); say(md+" serbest",z[q&(z.raw=="free")])
# simülatörü ayırt edebiliyor mu: yalnız tek mercekler, RGES'e karşı BinML
from sklearn.model_selection import cross_val_predict; from sklearn.metrics import roc_auc_score
o=tr[(tr.kind=="single")&tr.src.isin(["ml","binml"])]; y=(o.src=="ml").to_numpy(int); c=xgb.XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.1,n_jobs=2,verbosity=0); print("tek mercekte simülatör AUC",roc_auc_score(y,cross_val_predict(c,num(o),y,cv=5,method="predict_proba")[:,1])); c.fit(num(o),y); print(pd.Series(c.feature_importances_,FE).nlargest(8).round(3).to_dict()); print("asıl modelde önemli",pd.Series(m.feature_importances_,FE).nlargest(12).round(3).to_dict()); print("TAMAM",flush=True)
