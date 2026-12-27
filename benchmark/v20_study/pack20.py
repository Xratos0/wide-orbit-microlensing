import sys,os,json,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd,joblib,fit20 as F20,fit13 as X; from astrai.wide import v2_0 as W,v1,triage as T
M=joblib.load("/tmp/rt2/m20.joblib"); assert M["features"]==W.FEATURES
raw=lambda m:bytes(m.get_booster().save_raw("ubj")); joblib.dump(dict(find=[raw(m) for m in M["find"]],host=[raw(m) for m in M["host"]],find_threshold=M["th"],host_threshold=M["tb"]),W.MODEL,compress=("lzma",6)); print("boyut MB",W.MODEL.stat().st_size/1e6)
D=joblib.load("/tmp/rt2/fair13_tab.joblib"); d=D["dev"]; p,h=F20.score(M,d); a,b=W.scores(d); print("paketleme farkı",np.abs(p-a).max(),np.abs(h-b).max())
t=W.tiers(d); print(pd.Series(t).value_counts().to_dict()); r=np.random.default_rng(0); i=np.concatenate([r.choice(np.flatnonzero(t==k),10,replace=False) for k in(T.BOUND,T.SIGNAL,T.NONE)]); c=W.FEATURES; g=d.iloc[i].reindex(columns=c).apply(pd.to_numeric,errors="coerce").astype(float); g=g.astype(object).where(g.notna(),None)
W.GOLDEN.write_text(json.dumps(dict(columns=c,X=g.values.tolist(),p=[a[i].tolist(),b[i].tolist()])),encoding="utf-8")
W.MANIFEST.write_text(json.dumps(dict(surum="v2.0 adayı",tarih="2026-12-27",kor_test="test14 (bekliyor)",dosyalar={p.relative_to(T.REPO).as_posix():v1.sha(p) for p in W.files()}),indent=2,ensure_ascii=False),encoding="utf-8")
print("denetim",W.changed(),W.self_test())
# tek olay girişi = toplu satır (eski test13 eğrileri)
from astrai.wide.prepare2 import prepare; q=D["t13"]; q=q[q.md=="K"]; q=q.iloc[r.choice(len(q),40,replace=False)]; bad=0; mx=0
for n,row in zip(q.event_id,q.to_dict("records")):
    z=np.load(f"/tmp/vet/t13/lc/{n}.npz"); t_,m,s,_=prepare(z["t"],z["m"],z["e"]); f=W.features(t_,m,s); x,y=W.scores(pd.DataFrame([f])),W.scores(pd.DataFrame([row])); mx=max(mx,abs(x[0][0]-y[0][0]),abs(x[1][0]-y[1][0]))
print("tek olay - toplu en büyük puan farkı",mx)
