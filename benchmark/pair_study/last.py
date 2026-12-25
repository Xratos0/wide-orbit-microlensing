# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuçlar: docs/arastirma/2026-12-26-cift-kaynak-incelemesi.md
exec(open("/tmp/rt/setup3.py").read())
from scipy.stats import binomtest; import benchmark.end_blind_test as BT
U=pd.read_pickle("/tmp/rt/U3.pkl"); isc=lambda t:np.isin(np.asarray(t,object),list(T.CANDIDATES)); y=U.yeni; vis=U.x>160
for n,z in {"gerçek geniş":y&(U.kind=="planet")&(U.s>=2.5)&vis,"gerçek yakın":y&(U.kind=="planet")&(U.s<2.5)&vis,"ek geniş":y&(U.kind=="pair")&(U.s>=2.5)&vis,"ek yakın":y&(U.kind=="pair")&(U.s<2.5)&vis,"ikiz":y&(U.kind=="twin")}.items():
    a,b=isc(U.v2)[z],isc(U.v3)[z]; g,l=int((b&~a).sum()),int((a&~b).sum()); print(n,int(z.sum()),"kazanılan",g,"yitirilen",l,"p",round(binomtest(g,g+l).pvalue,4))
# eski tarif, eleme basamağı; katlar yalnız eski satırlardan ayrı bölündü (v3 ile aynı katlardaki ölçüm: fix.py)
from sklearn.model_selection import GroupKFold
O=U[~U.yeni].reset_index(drop=True); O["cand"]=isc(O.ilk2); O["kind"]=O.gk; o=np.empty(len(O),object)
for a,b in GroupKFold(5).split(O,groups=O.group): o[b]=V.apply(V.fit_model(O.iloc[a].reset_index(drop=True)),O.iloc[b],np.asarray(O.ilk2[b],object))[1]
for k,z in {"tek kaynak geniş":(O.kind=="planet")&(O.src=="ml")&(O.s>=2.5),"yakın":(O.kind=="planet")&(O.src=="ml")&(O.s<2.5),"serbest":O.kind=="free","tek RGES":(O.kind=="single")&(O.src=="ml"),"bstar":O.kind=="bstar","bsource":O.kind=="bsource","cv":O.kind=="cv"}.items(): print("eski tarif",k,round(isc(o)[z].mean(),3),"v3",round(isc(U[~U.yeni].v3)[z].mean(),3))
d=pd.read_pickle("/tmp/rt/d9.pkl"); r={x["event_id"]:x for x in map(json.loads,open("/tmp/vet/test9.jsonl"))}
x2=np.array([float(r[e]["info"].get("dchi2",np.nan)) for e in d.index]); an=np.array([bool(r[e]["info"].get("anomalous")) for e in d.index]); ml=(d.src=="ml").to_numpy(); k=d.kind.to_numpy(); w=np.where(ml,d.w,1.); g=d.group.to_numpy(); son=d.son.to_numpy()
m={"planet":ml&(k=="planet"),"single_ml":ml&(k=="single"),"single":~ml&(k=="single"),"bstar_an":(k=="bstar")&an,"bsource_an":(k=="bsource")&an,"tess":k=="tess","flare":k=="flare","free_pub":np.zeros(len(d),bool)}
def rate(n,c):
    if n=="free_pub": return np.zeros(1001)
    z=m[n]; c={T.BOUND:T.BOUND,T.SIGNAL:S.WEAK}[c]; h=son==c; return BT.boot_flare(x2[z],h[z],g[z]) if n in("tess","flare") else BT.boot(h[z],w[z],g[z])
p=BT.purity(rate); print("ZAYIF liste (serbestler hariç):",json.dumps(p["Kısa sinyal"],ensure_ascii=False)); print("gezegen ZAYIF ağırlıklı",BT.ci(rate("planet",T.SIGNAL)))
z=ml&(k=="planet")&(d.s>=2.5).to_numpy(); print("şart düşürdükleri: s ortanca",d.s[z&(son==S.WEAK)].median(),"görünür payı",(d.x[z&(son==S.WEAK)]>160).mean())
