# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuçlar: docs/arastirma/2026-12-26-cift-kaynak-incelemesi.md
s_=open("/tmp/rt/nat.py").read(); exec(s_.split('print("denetim')[0])
from sklearn.model_selection import GroupKFold
def mk(vis,keep):
    def f(n,c):
        if n=="planet" and vis:
            z=M_["planet"]&(o.x>160).to_numpy(); h=s9==c; return BT.boot(h[z],W[z],G_[z])
        if n=="bsource_an" and not keep: return np.zeros(1001)
        a=rate(n,c); return a*0.65+0.35*(RT[c]+(a if n=="single" else 0)) if n in("single_ml","single") else a
    return f
for v in (False,True):
    for k_ in (False,True):
        p=BT.purity(mk(v,k_)); print("görünür" if v else "hepsi","çift kaynak kanalı ayrıca" if k_ else "yerine geçti",{a:(b["saflık"],b["sahte"]) for a,b in p.items()})
U=pd.read_pickle("/tmp/rt/U3.pkl"); isc=lambda t:np.isin(np.asarray(t,object),list(T.CANDIDATES)); q=U.copy(); q["cand"]=isc(q.ilk2); q["kind"]=q.gk; b0=np.empty(len(q),object); old=(~q.yeni).to_numpy()
for a,b in GroupKFold(5).split(q,groups=q.group):
    a=a[old[a]]; b=b[old[b]]; b0[b]=V.apply(V.fit_model(q.iloc[a].reset_index(drop=True)),q.iloc[b],np.asarray(q.ilk2.iloc[b],object))[1]
for n,z in {"tek geniş":(q.kind=="planet")&(q.src=="ml")&(q.s>=2.5),"tek yakın":(q.kind=="planet")&(q.src=="ml")&(q.s<2.5),"serbest":q.kind=="free","tek mercek RGES":(q.kind=="single")&(q.src=="ml"),"bstar":q.kind=="bstar","bsource":q.kind=="bsource","cv":q.kind=="cv"}.items():
    z=z.to_numpy()&old; print(n,z.sum(),"mevcut",round(isc(b0)[z].mean(),4),"yeni",round(isc(q.v3)[z].mean(),4))
