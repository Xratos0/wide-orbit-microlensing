# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuç: docs/arastirma/2026-12-26-sonlu-kaynak-gelistirme.md
exec(open("/tmp/rt/setup3.py").read())
import benchmark.end_blind_test as BT
r=[json.loads(l) for l in open("/tmp/vet/natural.jsonl")]; print("hata",sum("error" in x for x in r)); r=[x for x in r if "error" not in x]
d,i,v=frame(r); d=pd.concat([d,pd.DataFrame([x["flare"] for x in r])],axis=1); h=H.apply(joblib.load(H.MODEL),d,v)[1]; f=F.apply(joblib.load(F.MODEL),d,h)[1]; son=S.apply(f,d.delta_chi2,np.array([x["run"] for x in r])); x2=np.array([x["info"]["dchi2_2"] for x in r])
w=pd.read_csv("benchmark/microlens_targets_end.csv").set_index("event_id").weight.reindex([e[5:] for e in d.event_id]).to_numpy(); g=d.group.to_numpy()
o=pd.read_pickle("/tmp/rt/d9.pkl"); os_=o.son.reindex([e[5:] for e in d.event_id]).to_numpy()
print("ikinci kaynak x2>25 payı",(x2>25).mean(),"ağırlıklı",np.average(x2>25,weights=w))
RT={}
for c in (T.BOUND,T.SIGNAL,H.HEAVY): RT[c]=BT.boot(son==c,w,g); print(c,"ikinci kaynaklı",int((son==c).sum()),"ağırlıklı",BT.ci(RT[c]),"| aynı olaylar tek kaynakla",int((os_==c).sum()),BT.ci(BT.boot(os_==c,w,g)))
# saflık: tek mercek kanalının 0,33-0,36'sı çift kaynaklı
m={x["event_id"]:x for x in map(json.loads,open("/tmp/vet/test9.jsonl"))}; dc=o.delta_chi2.to_numpy(); run=np.array([m[e]["run"] for e in o.index]); X2=np.array([float(m[e]["info"].get("dchi2",np.nan)) for e in o.index]); an=np.array([bool(m[e]["info"].get("anomalous")) for e in o.index]); ml=(o.src=="ml").to_numpy(); k=o.kind.to_numpy(); W=np.where(ml,o.w,1.); G_=o.group.to_numpy(); s9=o.son.to_numpy()
M_={"planet":ml&(k=="planet"),"free_pub":(k=="free")&(dc>=S.MIN_DCHI2)&(run>=S.MIN_RUN),"single_ml":ml&(k=="single"),"single":~ml&(k=="single"),"bstar_an":(k=="bstar")&an,"bsource_an":(k=="bsource")&an,"tess":k=="tess","flare":k=="flare"}
def rate(n,c):
    z=M_[n]; h=s9==c; return BT.boot_flare(X2[z],h[z],G_[z]) if n in("tess","flare") else BT.boot(h[z],W[z],G_[z])

from astrai.wide import finite as FI
q=pd.read_pickle("/tmp/rt/findev.pkl").set_index("event_id"); hit=pd.Series([FI.is_finite_source(r) for r in q.to_dict("records")],index=q.index); 
q["grup"]=np.where(q.kind.str.startswith("planet"),np.where(q.src=="ml",np.where(q.s.astype(float)>=2.5,"RGES geniş","RGES yakın"),"BinML gezegen"),q.src+" "+q.kind); print(hit.groupby(q.grup).agg(["sum","size"]).to_string()); print("elenen gezegenler",list(q.index[hit&q.kind.str.startswith("planet")]))
z=np.array([bool(hit.get(e,False)) for e in o.index]); print("test9 BinML tek mercek BAĞLI",int(((s9==T.BOUND)&M_["single"]).sum()),"->",int(((s9==T.BOUND)&M_["single"]&~z).sum()))
def mk(new):
    def f(n,c):
        if n=="planet":
            y=M_["planet"]&(o.x>160).to_numpy(); return BT.boot((s9==c)[y],W[y],G_[y])
        if n=="bsource_an": return np.zeros(1001)
        if n in("single","single_ml"):
            y=M_[n]; h=(s9==c)&~(z if new else False); a=BT.boot(h[y],W[y],G_[y]); return a*0.65+0.35*(RT[c]+(a if n=="single" else 0))
        return rate(n,c)
    return f
for nm in (False,True): print("yeni" if nm else "eski",json.dumps(BT.purity(mk(nm))["Bağlı gezegen"],ensure_ascii=False))
