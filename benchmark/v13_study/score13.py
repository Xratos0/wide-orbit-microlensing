import sys,os,json,glob,warnings; warnings.filterwarnings("ignore"); sys.path[:0]=["/tmp/run4","/tmp/rt2"]; os.chdir("/tmp/run4")
import numpy as np,pandas as pd
from benchmark.bound_test import chain; from benchmark import roman_noise as N
M=pd.DataFrame([json.loads(l) for l in open("/tmp/vet/dev13/make.jsonl")]).set_index("e")
def load(md,v):
    r=[json.loads(l) for l in open(f"/tmp/vet/dev13/rows_{md}_{v}.jsonl")]; g=[x for x in r if "error" not in x]; d,t=chain(g); d["t"]=np.asarray(t,object); d["e"]=[x["event_id"].rsplit("_",1)[0] for x in g]; return d.set_index("e").drop(columns=["kind"]).join(M[["k","x","s","host"]]),len(r)-len(g)
def summ(d):
    c=d.t.isin(N.T.CANDIDATES); w=c|(d.t==N.H.HEAVY); o={}
    p=(d.k=="rgplanet"); o["gez_genis"]=w[p&(d.s>=2.5)].mean(); o["gez_yakin"]=w[p&(d.s<2.5)].mean()
    for a,b in((160,500),(500,2000),(2000,1e15)): o[f"g{a}"]=w[p&(d.s>=2.5)&(d.x>a)&(d.x<=b)].mean()
    o["serbest"]=c[d.k=="rgfree"].mean(); o["binml_genis"]=w[d.k=="planet_wide"].mean()
    for k in("single","bstar","flat"): o["!"+k]=c[d.k==k].mean()
    return o
if __name__=="__main__":
    print(M.groupby("k").size().to_dict(), "kullanilan",M.groupby("k")["use"].sum().to_dict() if "use" in M else "", "hata",M.get("err",pd.Series(dtype=object)).notna().sum()); R={}
    for f in sorted(glob.glob("/tmp/vet/dev13/rows_*.jsonl")):
        _,md,v=os.path.basename(f)[:-6].split("_"); 
        try: d,e=load(md,v); R[f"{md}_{v}"]={**summ(d),"n_genis":int(((d.k=="rgplanet")&(d.s>=2.5)).sum()),"hata":e}
        except Exception as x: print(f,repr(x)[:200])
    print(pd.DataFrame(R).round(3).to_string())
