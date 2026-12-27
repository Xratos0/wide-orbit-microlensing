"""Basit yöntem kıyası: aynı eğitim olaylarıyla tek sınıflandırıcı ile 1.3 zinciri. Eşik geliştirmede eşit yanlış aday sayısına göre seçilir, test12'de ölçülür (test sonrası)."""
import sys,os,json,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,xgboost as xgb; import fit13 as X; from astrai.wide import triage as T,vet as V,heavy as H,flare as F,v1_3 as W; from benchmark import v13_blind_test as B
FE=list(dict.fromkeys([*T.FEATURES,*V.FEATURES,*F.NAMES,"delta_chi2","run"]))
n=pd.read_pickle("/tmp/rt2/n13.pkl"); h=pd.read_parquet(H.TABLE); tr=pd.concat([n.assign(new=1),h.assign(new=0)],ignore_index=True).reindex(columns=[*FE,"kind","group","new"])
for c in FE: tr[c]=pd.to_numeric(tr[c],errors="coerce").astype(float)
cl=np.where(tr.kind.isin(["planet"]),1,np.where(tr.kind=="free",2,0)); print("eğitim",len(tr),np.bincount(cl))
def tab(rows):
    for r in rows: r.setdefault("info",{})
    d=X.table(rows); return d
def prep(d): return d.reindex(columns=FE).apply(pd.to_numeric,errors="coerce").astype(float)
dK=joblib.load("/tmp/rt2/dd_K.pkl"); dK["raw"]=dK.k.replace({"rgplanet":"planet","rgfree":"free"}); v=tab([json.loads(l) for l in open("/tmp/rt2/var13.jsonl")]); dev=pd.concat([dK,v],ignore_index=True); dev["C"]=W.tiers(dev,dev.run)
raw=[r for r in map(json.loads,open("/tmp/vet/t12/test12.jsonl")) if "cut" in r and r["ver"]=="b"]; te=tab(raw); te["md"]=[r["md"] for r in raw]; te["C"]=W.tiers(te,te.run); te["e"]=[r["e"] for r in raw]; te["S"]=te.e.map(pd.read_csv(B.TARGETS).set_index("event_id").s)
P={"dev":0,"te":0}; k=5
for s in range(k):
    m=xgb.XGBClassifier(objective="multi:softprob",n_estimators=600,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.7,min_child_weight=3,random_state=s,n_jobs=2,verbosity=0).fit(tr[FE],cl)
    P["dev"]=P["dev"]+m.predict_proba(prep(dev))/k; P["te"]=P["te"]+m.predict_proba(prep(te))/k
np.savez("/tmp/rt2/base13.npz",dev=P["dev"],te=P["te"])
FA=["single","bstar","bsource","eruptive","lpv","flare","tess","sim_cv","cv","flat"]; K=te.md=="K"
ok=lambda d:T.measurable(d.delta_chi2,d.n_event_points)
sd,st=(1-P["dev"][:,0])*ok(dev),(1-P["te"][:,0])*ok(te); cand=lambda d:d.C.isin(T.CANDIDATES).to_numpy(); fd=dev.raw.isin(FA).to_numpy(); ft=(te.raw.isin(FA)&K).to_numpy()
nd=int(cand(dev)[fd].sum()); th=np.sort(sd[fd])[::-1][nd]; nt=int(cand(te)[ft].sum()); th2=np.sort(st[ft])[::-1][nt]; print("geliştirmede yanlış aday",nd,"/",fd.sum(),"eşik",th,"| testte eşit yanlış eşiği",th2,nt,"/",ft.sum())
G={"geniş":(te.raw=="planet")&(te.S>=2.5),"geniş 160-500":(te.raw=="planet")&(te.S>=2.5)&(te.x.between(160,500)),"geniş 500-2000":(te.raw=="planet")&(te.S>=2.5)&(te.x.between(500,2000)),"geniş >2000":(te.raw=="planet")&(te.S>=2.5)&(te.x>2000),"yakın":(te.raw=="planet")&(te.S<2.5),"serbest":te.raw=="free",**{x:te.raw==x for x in FA if (te.raw==x).any()}}
for md in("K","O"):
    for g,q in G.items():
        i=(q&(te.md==md)).to_numpy()
        if i.sum(): a=cand(te)[i]; b=st[i]>th; c=st[i]>th2; o=np.argsort(te.e[i].to_numpy()); print(md,g,i.sum(),"zincir",round(a.mean(),3),"tek model",round(b.mean(),3),"fark",B.paired(a[o],b[o]),"| eşit yanlış",round(c.mean(),3),B.paired(a[o],c[o]))
# BAĞLI etiketi: serbestte geliştirmedeki pay eşitlenir
pb=lambda p:p[:,1]/(p[:,1]+p[:,2]+1e-9); D=(dev.raw=="free").to_numpy(); nb=int((dev.C==T.BOUND)[D].sum()); z=np.where(sd>th,pb(P["dev"]),0); tb=np.sort(z[D])[::-1][nb]; zt=np.where(st>th,pb(P["te"]),0); print("BAĞLI eşiği",tb)
for md in("K","O"):
    for g in("geniş","yakın","serbest","single","bstar","bsource"):
        i=(G[g]&(te.md==md)).to_numpy()
        if i.sum(): print(md,g,"zincir BAĞLI",round((te.C[i]==T.BOUND).mean(),3),"tek model BAĞLI",round((zt[i]>tb).mean(),3))
print("TAMAM")
