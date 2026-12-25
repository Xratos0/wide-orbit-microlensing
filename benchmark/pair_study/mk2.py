# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuçlar: docs/arastirma/2026-12-26-cift-kaynak-incelemesi.md
exec(open("/tmp/rt/setup3.py").read())
rd=lambda p:[r for r in map(json.loads,open(p)) if "error" not in r]
r9=[r for r in rd("/tmp/vet/test9.jsonl") if r["src"]=="ml" and r["kind"]=="planet"]; rn=[r for r in rd("/tmp/vet/v3_train.jsonl") if r["kind"]=="planet"]
d,i,v=frame(r9+rn); d["c"]=np.isin(v,T.CANDIDATES); d["yeni"]=[False]*len(r9)+[True]*len(rn); B=d.set_index("event_id")[["c","yeni","ok","status_full"]]
B["x"]=pd.Series(json.load(open("/tmp/rt/psig.json"))); B=B.join(Z[["cs","Source_Is_Binary","Planet_s","Planet_q","ObsGroup_0_chi2","final_weight"]]); B["genis"]=B.Planet_s>=2.5; B.to_pickle("/tmp/rt/B.pkl")
cs=B[B.cs]; low=cs[cs.x<60]; hi=cs[(cs.x>300)&(cs.x<20000)]
S_={"sinyalsiz geniş kaçan":low[low.genis&~low.c].sample(60,random_state=1),"sinyalsiz geniş yakalanan":low[low.genis&low.c].sample(40,random_state=1),"sinyalsiz yakın kaçan":low[~low.genis&~low.c].sample(60,random_state=1),"sinyalli denetim":hi.sample(50,random_state=1)}
pd.concat([pd.DataFrame(dict(e=g.index,k=k,x=g.x.values,obs=g.ObsGroup_0_chi2.values)) for k,g in S_.items()]).to_csv("/tmp/rt/fit2_jobs.csv",index=False)
