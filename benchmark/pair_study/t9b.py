# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuçlar: docs/arastirma/2026-12-26-cift-kaynak-incelemesi.md
exec(open("/tmp/rt/setup3.py").read())
rd=lambda p:[r for r in map(json.loads,open(p)) if "error" not in r]
r=rd("/tmp/vet/test9.jsonl"); d,i,v=frame(r); d=pd.concat([d,pd.DataFrame([x["flare"] for x in r])],axis=1); run=np.array([x["run"] for x in r])
h=H.apply(joblib.load(H.MODEL),d,v)[1]; f=F.apply(joblib.load(F.MODEL),d,h)[1]; son=S.apply(f,d.delta_chi2,run); d["vet"]=v; d["son"]=son; d["src2"]=d.src
d=d.set_index("event_id"); d["x"]=pd.Series(json.load(open("/tmp/rt/psig.json"))); d["cs"]=Z.cs.reindex(d.index).fillna(False); d["s"]=Z.Planet_s.reindex(d.index); d["w"]=pd.read_csv("benchmark/microlens_targets_end.csv").set_index("event_id").weight; d.to_pickle("/tmp/rt/d9.pkl")
C=list(T.CANDIDATES); C1=C+[H.HEAVY]; C2=C1+[S.WEAK]; ci=lambda z,c:[round(q,3) for q in T.group_ci(np.isin(d.son[z],c),d.group[z])]
p=(d.kind=="planet")&(d.src=="ml"); print("görünür (x>160) gezegenler: son zincir aday+ağır | +zayıf | eleme sonrası")
for n,z in {"geniş tek":p&(d.s>=2.5)&~d.cs,"geniş çift":p&(d.s>=2.5)&d.cs,"geniş hepsi":p&(d.s>=2.5),"yakın tek":p&(d.s<2.5)&~d.cs,"yakın çift":p&(d.s<2.5)&d.cs}.items():
    q=z&(d.x>160); print(n,"hepsi",z.sum(),"görünür",q.sum(),ci(q,C1),ci(q,C2),round(np.isin(d.vet[q],C).mean(),3))
print("öncelik listeleri, olay sayısı: birinci / yalnız zayıf")
for n,z in {"RGES geniş gezegen":p&(d.s>=2.5),"RGES yakın gezegen":p&(d.s<2.5),"RGES serbest":(d.kind=="free"),"RGES tek mercek":(d.kind=="single")&(d.src=="ml"),"BinML tek":(d.kind=="single")&(d.src!="ml"),**{k:(d.kind==k) for k in ("bstar","bsource","eruptive","lpv","flare","tess")}}.items(): print(n,z.sum(),np.isin(d.son[z],C1).sum(),(d.son[z]==S.WEAK).sum())
z=(d.kind=="single")&(d.src=="ml"); print("tek mercek zayıf ağırlıklı",np.average(d.son[z]==S.WEAK,weights=d.w[z])); z=d.kind=="free"; print("serbest zayıf ağırlıklı",np.average(d.son[z]==S.WEAK,weights=d.w[z])); z=p&(d.s>=2.5); print("geniş zayıf ağırlıklı",np.average(d.son[z]==S.WEAK,weights=d.w[z]),"birinci",np.average(np.isin(d.son[z],C1),weights=d.w[z]))
