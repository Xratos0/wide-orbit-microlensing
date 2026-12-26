# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir.
exec(open("/tmp/rt/setup3.py").read())
import multiprocessing as mp
import benchmark.end_blind_test as BT, benchmark.bound_test as B
from astrai.wide import lensfit as L
CV="/tmp/vet/bound_test10"
def one(a):
    e,cp,cs=a; z=Z.loc[e]; c=np.load(f"{CV}/{e}.npz"); FT=L.Fitter(c["t"],c["m"].astype(float),c["e"].astype(float)); FT.t,FT.f,FT.s=FT.raw
    s,q=z.Planet_s,z.Planet_q; al=math.radians(z.alpha)+math.pi; te=z.tE_helio; best=(np.inf,None)
    for cm in (-1,0,1):
        d=q/(1+q)*s*cm; p=np.array([math.log(s),math.log(q),z.u0lens1+d*math.sin(al),al,math.log(max(z.rho,1.1e-4)),math.log(te),z.t0lens1-2450000+d*math.cos(al)*te]); r=FT._refine(p,math.log(1e-6),math.log(.03),60); best=min(best,r,key=lambda x:x[0])
    return dict(e=e,s=s,q=q,tE=te,cs=bool(z.cs),n=len(FT.t),dogru=best[0]-len(FT.t),bizim=cp-len(FT.t),yildiz=cs-len(FT.t))
if __name__=="__main__":
    fit=pd.DataFrame([json.loads(l) for l in open("/tmp/vet/test10_fits.jsonl")]).set_index("event_id")
    raw=[json.loads(l) for l in open("/tmp/vet/test10.jsonl")]; info={r["event_id"]:r["info"] for r in raw}; kd={r["event_id"]:r["kind"] for r in raw}
    x=B.visible([e for e in fit.index if e.startswith("ev-")],CV); los=[e for e in fit.index if e.startswith("ev-") and fit.star[e]]
    R=pd.DataFrame(mp.get_context("fork").Pool(2).map(one,[(e,fit.lens[e]["chi_planet"],fit.lens[e]["chi_star"]) for e in los],chunksize=1)); R["x"]=[x[e] for e in R.e]; R["geri_gelir"]=R.dogru<R.yildiz+9
    pd.set_option("display.width",200); print(R.round(4).to_string())
    # eşik değişse: test10 artık geliştirme verisi
    v=[e for e in x if x[e]>160]; w=[e for e in v if Z.Planet_s[e]>=2.5]; b=[e for e in fit.index if kd[e]=="bstar"]
    for th in (9,20,30,50,100): 
        g=lambda E: np.mean([bool(isinstance(fit.lens[e],dict) and fit.lens[e]["fit_ok"] and fit.lens[e]["dchi"]>th) for e in E]); print("eşik",th,"çift yıldız",round(g(b),3),"görünür",round(g(v),3),"geniş",round(g(w),3))
    # saflık
    d,t=B.chain(raw); t=np.asarray(t,object); k=d.kind.to_numpy(); fin=fit.finite.reindex(d.event_id).fillna(False).to_numpy(bool); star=fit.star.reindex(d.event_id).fillna(False).to_numpy(bool); an=np.array([bool(info[e].get("anomalous")) for e in d.event_id]); G=d.event_id.to_numpy(); one_=np.ones(len(d))
    r=[json.loads(l) for l in open("/tmp/vet/natural.jsonl")]; r=[y for y in r if "error" not in y]; dn,i,vn=frame(r); dn=pd.concat([dn,pd.DataFrame([y["flare"] for y in r])],axis=1)
    sn=S.apply(F.apply(joblib.load(F.MODEL),dn,H.apply(joblib.load(H.MODEL),dn,vn)[1])[1],dn.delta_chi2,np.array([y["run"] for y in r])); wn=pd.read_csv("benchmark/microlens_targets_end.csv").set_index("event_id").weight.reindex([e[5:] for e in dn.event_id]).to_numpy(); RT={c:BT.boot(sn==c,wn,dn.group.to_numpy()) for c in (T.BOUND,T.SIGNAL)}
    o=pd.read_pickle("/tmp/rt/d9.pkl"); m={y["event_id"]:y for y in map(json.loads,open("/tmp/vet/test9.jsonl"))}; dc=o.delta_chi2.to_numpy(); run=np.array([m[e]["run"] for e in o.index]); X2=np.array([float(m[e]["info"].get("dchi2",np.nan)) for e in o.index]); ml=(o.src=="ml").to_numpy(); k9=o.kind.to_numpy(); W=np.where(ml,o.w,1.); G9=o.group.to_numpy(); s9=o.son.to_numpy()
    M={"planet":ml&(k9=="planet")&(o.x>160).to_numpy(),"free_pub":(k9=="free")&(dc>=S.MIN_DCHI2)&(run>=S.MIN_RUN),"single_ml":ml&(k9=="single"),"tess":k9=="tess","flare":k9=="flare"}
    vis=np.isin(d.event_id,v); pw=np.ones(vis.sum())
    def mk(mode):
        drop={"yok":np.zeros(len(d),bool),"finite":fin,"ikisi":fin|star}[mode]
        def f(n,c):
            if n=="bsource_an": return np.zeros(1001)
            if n in("bstar_an","single"):
                y=(k==n.split("_")[0])&(an if n=="bstar_an" else True); a=BT.boot(((t==c)&~drop)[y],one_[y],G[y]); return a if n=="bstar_an" else a*.65+.35*(RT[c]+a)
            z=M[n]; h=s9==c; a=BT.boot_flare(X2[z],h[z],G9[z]) if n in("tess","flare") else BT.boot(h[z],W[z],G9[z])
            if n=="planet" and c==T.BOUND: q=vis&(t==c); a=a*BT.boot(~drop[q],np.ones(q.sum()),G[q],seed=3)
            if n=="single_ml": a=a*.65+.35*RT[c]
            return a
        return f
    for mode in("yok","finite","ikisi"): print(mode,json.dumps(BT.purity(mk(mode))["Bağlı gezegen"],ensure_ascii=False))
