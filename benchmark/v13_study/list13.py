exec(open("/tmp/rt/setup3.py").read())
import json
D=["curves","test4","heavy_test5","heavy_train","flare_test6","strong_test7","bound_test10"]
have={f[:-4] for d in D for f in os.listdir(f"/tmp/vet/{d}") if f.startswith("ev-")}-set(pd.read_csv("benchmark/microlens_targets_end.csv").event_id)
h=Z.loc[[e for e in have if e in Z.index]]; h=h[~h.cs]; kind=lambda z:np.where(z.Planet_q>0,np.where(z.Planet_q<=.03,"planet","bstar_ml"),np.where(z.Lens_Mass<13*9.546e-4,"free","single_ml"))
h=h.assign(k=kind(h)); print("elde",h.k.value_counts().to_dict(),"geniş",((h.k=="planet")&(h.Planet_s>=2.5)).sum())
n=Z[~Z.index.isin(used)&~Z.index.isin(have)&~Z.cs]; n=n[n.ObsGroup_0_chi2>160]; n=n.assign(k=kind(n)); rs=12013
new=pd.concat([n[(n.k=="planet")&(n.Planet_s>=2.5)].sample(1500,random_state=rs),n[(n.k=="planet")&(n.Planet_s<2.5)].sample(500,random_state=rs),n[n.k=="free"].sample(400,random_state=rs)])
new.assign(rgespit_event_id=new.event_id).drop(columns="event_id").rename_axis("event_id")[["rgespit_event_id","sim_label","k","Planet_q","Planet_s","tE_ref"]].to_csv("/tmp/rt2/new13.csv")
j=[(k,e,r) for e,k in h.k.items() if k!="bstar_ml" for r in range(2 if k=="planet" else 1)]
j+=[(k,str(i),0) for k,m in dict(bstar=1600,single=1000,eruptive=600,lpv=300,flare=600,bsource=700,planet_heavy=400,planet_wide=250,planet_close=250,tess=800,sim_cv=700,sim_bsource=400,sim_bstar=700,flat=300).items() for i in range(m)]
j=[j[i] for i in np.random.default_rng(0).permutation(len(j))]
h.rename_axis("event_id")[["k"]].to_csv("/tmp/rt2/l13a.csv"); json.dump(j,open("/tmp/rt2/l13a.csv.jobs","w")); print("is",len(j),pd.Series([x[0] for x in j]).value_counts().to_dict())
