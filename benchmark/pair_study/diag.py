# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir. Sonuç: docs/arastirma/2026-12-25-mercek-modeli-sonuc.md
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
exec(open("/tmp/rt/setup3.py").read())
import multiprocessing as mp
from astrai.wide import lensfit as L; from benchmark import lensfit_rows as LR
CV=["/tmp/vet/test4","/tmp/vet/heavy_test5","/tmp/vet/heavy_train","/tmp/vet/flare_test6"]
def one(a):
    e,cp,cs,q0=a; z=Z.loc[e]
    try:
        from pathlib import Path; LR._C["curves"]=[Path(c) for c in CV]
        F=L.Fitter(*LR.curve(e)); F.t,F.f,F.s=F.raw; n=len(F.t); best=np.inf; bp=None; raw0=np.inf
        s,q=z.Planet_s,z.Planet_q; al=math.radians(z.alpha)+math.pi; te=z.tE_helio
        for cm in (-1,0,1):
            for dt in (0,):
                d=q/(1+q)*s*cm; p=np.array([math.log(s),math.log(q),z.u0lens1+d*math.sin(al),al,math.log(max(z.rho,1.1e-4)),math.log(te),z.t0lens1-2450000+d*math.cos(al)*te])
                c=float((F.residual(p)**2).sum()); raw0=min(raw0,c)
                r=F._refine(p,math.log(1e-7) if False else math.log(1e-6),math.log(.03),60)
                if r[0]<best: best,bp=r
        return e,n,raw0,best,cp,cs,float(np.exp(bp[1])),float(np.exp(bp[0]))
    except Exception as ex: return e,0,np.nan,np.nan,cp,cs,np.nan,str(ex)[:60]
if __name__=="__main__":
    r=pd.DataFrame([json.loads(x) for x in open("/tmp/vet/test8.jsonl")]); t=pd.read_csv("benchmark/microlens_targets_lens.csv").rename(columns={"q":"q0","s":"s0"}); d=t.merge(r,on="event_id"); b=d[(d.kind=="planet")&d.star]
    R=mp.get_context("fork").Pool(2).map(one,b[["event_id","chi_planet","chi_star","q0"]].values.tolist(),chunksize=1)
    q=pd.DataFrame(R,columns=["e","n","gercek_ham","gercek_iyi","bizim_gez","yildiz","q","s"]).merge(b[["event_id","s0","q0"]],left_on="e",right_on="event_id").drop(columns="event_id")
    for c in ("gercek_ham","gercek_iyi","bizim_gez","yildiz"): q[c]-=q.n
    q["kazanan_gezegen"]=q.gercek_iyi<q.yildiz+9; pd.set_option("display.width",220); print(q.sort_values("s0").round(4).to_string(index=False)); print("doğru başlangıçla gezegen kurtulur:",q.kazanan_gezegen.sum(),"/",len(q),"geniş",q[q.s0>=2.5].kazanan_gezegen.sum(),"/",(q.s0>=2.5).sum())
    # yanlış "bağlı" tek mercekler
    d9=pd.read_pickle("/tmp/rt/d9.pkl"); m={x["event_id"]:x for x in map(json.loads,open("/tmp/vet/test9.jsonl"))}
    for nm,z in (("BinML tek",(d9.kind=="single")&(d9.src!="ml")),("RGES tek",(d9.kind=="single")&(d9.src=="ml"))):
        z=z&d9.son.isin(T.CANDIDATES); print(nm,z.sum())
        for e in d9.index[z]:
            i=m[e]["info"] if nm[0]=="B" else dict(tE=Z.tE_helio[e],u0=Z.u0lens1[e],rho=Z.rho[e],M_J=Z.Lens_Mass[e]/9.546e-4,piE=Z.piE[e]); f=m[e]["cut"]["fit"]; print("  ",d9.son[e][:14],{k:(round(v,4) if isinstance(v,float) else v) for k,v in i.items() if k in("tE","u0","rho","M_J","piE","kind","fs","base","teff")},"rho/|u0| %.2f"%(i.get("rho",0)/max(abs(i.get("u0",9)),1e-9)),"fazla χ² %.0f"%(f["chi2"]-f["dof"]),"fit tE %.2f"%f["tE"])
    a=[(m[e]["info"].get("rho",0)/max(abs(m[e]["info"].get("u0",9)),1e-9)>1) for e in d9.index[(d9.kind=="single")&(d9.src!="ml")]]; print("BinML teklerde rho>u0 payı",np.mean(a)); g=d9.index[(d9.kind=="single")&(d9.src=="ml")]; print("RGES teklerde rho>u0 payı",(Z.rho[g]>Z.u0lens1[g].abs()).mean())
