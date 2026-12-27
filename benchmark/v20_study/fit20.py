"""Sürüm 2.0: bulucu (5 tohumlu tek model) + ana yıldız ayrımı. Eşikler yalnız eğitim olaylarının gruplu çapraz doğrulama puanlarından."""
import sys,os,json,warnings,time; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,xgboost as xgb,v2dev as D
from sklearn.model_selection import GroupKFold
from astrai.wide import triage as T
SEEDS=range(5); FALSE=.01; FREE_AS_BOUND=.05; HOST=160.
def hostclf(s): return xgb.XGBClassifier(objective="binary:logistic",n_estimators=300,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.7,min_child_weight=3,random_state=s,n_jobs=2,verbosity=0)
def main():
    tr,_=D.data(); X=D.num(tr); y=tr.kind.isin(["planet","free"]).to_numpy(int); c=D.target(tr,{}); w=D.weights(tr,{}); F=list(GroupKFold(5).split(X,groups=tr.group)); p=np.zeros(len(tr)); t0=time.time()
    for a,b in F:
        for s in SEEDS: p[b]+=1-D.new(s).fit(X.iloc[a],c[a],sample_weight=w[a]).predict_proba(X.iloc[b])[:,0]
        print("kat",round(time.time()-t0),flush=True)
    p/=len(SEEDS); q=(tr.new==1).to_numpy(); ok=T.measurable(tr.delta_chi2,tr.n_event_points); sc=p*ok; g=lambda k,s:(q&(tr.kind==k)&(tr.src==s)).to_numpy()
    N=[g("single","ml"),g("single","binml"),g("bstar","binml"),g("bsource","binml")]; lo,hi=0.,1.
    for _ in range(50): m=(lo+hi)/2; lo,hi=(m,hi) if np.mean([(sc[i]>m).mean() for i in N])>FALSE else (lo,m)
    th=hi; print("bulucu eşiği",th,[round((sc[i]>th).mean(),4) for i in N])
    H=json.load(open("/tmp/rt2/host20.json")); n=pd.read_pickle("/tmp/rt2/n13.pkl"); h=np.full(len(tr),np.nan); h[:len(n)]=[H.get(e,np.nan) if k=="planet" and s=="ml" else np.nan for e,k,s in zip(n.group,n.kind,n.src)]
    z=q&(tr.src=="ml").to_numpy()&((tr.kind=="free").to_numpy()|np.isfinite(h)); yh=(h>HOST)[z].astype(int); Xh=X[z].reset_index(drop=True); wh=np.where(yh==1,.5/yh.mean(),.5/(1-yh.mean())); gh=tr.group[z].to_numpy(); ph=np.zeros(len(yh))
    for a,b in GroupKFold(5).split(Xh,groups=gh):
        for s in SEEDS: ph[b]+=hostclf(s).fit(Xh.iloc[a],yh[a],sample_weight=wh[a]).predict_proba(Xh.iloc[b])[:,1]/len(SEEDS)
    fr=(tr.kind=="free").to_numpy()[z]&(sc[z]>th); tb=float(np.quantile(ph[fr],1-FREE_AS_BOUND)); cand=sc[z]>th; s_=pd.to_numeric(tr.s).to_numpy()[z]; pl=np.isfinite(h[z]); print("yıldız eşiği",tb,"| adaylarda BAĞLI payı: görünür yakın",(ph>tb)[cand&(yh==1)&(s_<2.5)].mean(),"görünür geniş",(ph>tb)[cand&(yh==1)&(s_>=2.5)].mean(),"görünmez geniş",(ph>tb)[cand&pl&(yh==0)].mean(),"serbest",(ph>tb)[fr].mean(),"n",(cand&(yh==1)&(s_>=2.5)).sum(),(cand&pl&(yh==0)).sum())
    M=dict(find=[D.new(s).fit(X,c,sample_weight=w) for s in SEEDS],host=[hostclf(s).fit(Xh,yh,sample_weight=wh) for s in SEEDS],th=float(th),tb=tb,features=list(X.columns)); joblib.dump(M,"/tmp/rt2/m20.joblib"); joblib.dump(dict(p=p,sc=sc,ph=ph,z=z,h=h),"/tmp/rt2/m20_oof.joblib"); print("TAMAM",flush=True)
def score(M,d):
    x=D.num(d)[M["features"]]; ok=T.measurable(d.delta_chi2,d.n_event_points); p=(1-sum(m.predict_proba(x)[:,0] for m in M["find"])/len(M["find"]))*ok; h=sum(m.predict_proba(x)[:,1] for m in M["host"])/len(M["host"]); return p,h
if __name__=="__main__": main()
