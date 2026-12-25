# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuçlar: docs/arastirma/2026-12-26-cift-kaynak-incelemesi.md
exec(open("/tmp/rt/setup3.py").read())
from sklearn.model_selection import GroupKFold
rd=lambda p:[r for r in map(json.loads,open(p)) if "error" not in r]
def psig(e):
    z=Z.loc[e]; c=load(e)
    if c is None: return np.nan
    t,f,s=c
    try: return float((((Abin(t,z,-1)-A(t,z.t0lens1-2450000,max(abs(z.u0lens1),1e-3),z.tE_helio))*z.fs_F146)/s).__pow__(2).sum())
    except Exception: return np.nan
rn=rd("/tmp/vet/v3_train.jsonl"); N_,i,v=frame(rn); N_["ilk2"]=i; N_["v2"]=v; N_["yeni"]=True; N_["s"]=[r["info"].get("s",np.nan) for r in rn]
P=json.load(open("/tmp/rt/psig.json")); base=[e.replace("pair-","") for e in N_[N_.kind=="pair"].event_id]
if not os.path.exists("/tmp/rt/psig_pair.json"):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as p: q=dict(zip(base,p.map(psig,base,chunksize=20)))
    json.dump(q,open("/tmp/rt/psig_pair.json","w"))
P.update(json.load(open("/tmp/rt/psig_pair.json"))); N_["x"]=[P.get(e.replace("pair-",""),np.nan) for e in N_.event_id]
ro=rd("/tmp/vet/train.jsonl"); O_,i,v=frame(ro); O_["ilk2"]=i; O_["v2"]=v; O_["yeni"]=False; O_["s"]=[(r.get("info") or {}).get("s",np.nan) for r in ro]; O_["x"]=np.nan
U=pd.concat([N_,O_],ignore_index=True); U["gk"]=U.kind.replace({"pair":"planet"})
pos_new=U.yeni&(U.gk=="planet"); U["egit"]=~pos_new|(U.x>160)          # görünür sinyali olmayan "gezegen" eğitime girmez
print("eğitim yeni:",U[U.yeni&U.egit].kind.value_counts().to_dict(),"dışarıda",int((~U.egit).sum()),flush=True)
d_,src=T.load_tables(T.ROWS,T.META,T.BINARY_SOURCE); dt=d_[d_.split=="train"].reset_index(drop=True); dv=d_[d_.split=="dev"].reset_index(drop=True)
Tk=U[U.yeni&U.egit].copy(); Tk["kind"]=Tk.gk
isc=lambda t:np.isin(np.asarray(t,object),list(T.CANDIDATES))
k=GroupKFold(5); t3=np.empty(len(U),object); f3=t3.copy()
folds=list(k.split(U,groups=U.group))
for a,b in folds:
    tr_=Tk[Tk.index.isin(a)]; m=T.fit_model(pd.concat([dt,tr_],ignore_index=True),src); t3[b]=T.predict(m,U.iloc[b])[1]; print("eşik",round(m.threshold,3),round(m.bound_threshold,3),flush=True)
U["ilk3"]=t3; W=U.copy(); W["cand"]=isc(t3); W["kind"]=W.gk
for a,b in folds:
    g=W.iloc[a]; g=g[g.egit]; vm=V.fit_model(g.reset_index(drop=True)); f3[b]=V.apply(vm,W.iloc[b],t3[b])[1]
U["v3"]=f3; U.to_pickle("/tmp/rt/U3.pkl")
kk,y=U.kind,U.yeni; vis=U.x>160
S_={"gerçek çift kaynak geniş, görünür":y&(kk=="planet")&(U.s>=2.5)&vis,"gerçek çift kaynak yakın, görünür":y&(kk=="planet")&(U.s<2.5)&vis,"gerçek çift kaynak, x<60":y&(kk=="planet")&(U.x<60),"eklenmiş kaynak geniş, görünür":y&(kk=="pair")&(U.s>=2.5)&vis,"eklenmiş kaynak yakın, görünür":y&(kk=="pair")&(U.s<2.5)&vis,"gezegensiz ikiz":y&(kk=="twin"),"tek kaynak geniş":~y&(kk=="planet")&(U.src=="ml")&(U.s>=2.5),"tek kaynak yakın":~y&(kk=="planet")&(U.src=="ml")&(U.s<2.5),"serbest":~y&(kk=="free"),"tek mercek RGES":~y&(kk=="single")&(U.src=="ml"),"sim bstar":~y&(kk=="bstar"),"sim bsource":~y&(kk=="bsource"),"cv":~y&(kk=="cv"),"değişen":~y&(kk=="variable")}
R=pd.DataFrame({n:dict(n=int(z.sum()),v2_ilk=isc(U.ilk2)[z].mean(),v3_ilk=isc(U.ilk3)[z].mean(),v2=isc(U.v2)[z].mean(),v3=isc(U.v3)[z].mean()) for n,z in S_.items()}).T.round(3); print(R.to_string())
