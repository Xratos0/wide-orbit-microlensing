import sys,os,json,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"/tmp/run4"); os.chdir("/tmp/run4")
import numpy as np,pandas as pd,multiprocessing as mp; from pathlib import Path; from benchmark import v13_blind_test as B, roman_noise as N
W="/tmp/vet/t12"; POOL="/tmp/vet/pool_c.npz"; OUT="/tmp/rt2/overlap.jsonl"
def work(j):
    k,e=j; o=[]
    try:
        cs,info=B.curves(k,e)
        if "K" not in cs: return []
        for v,p in(("a",B.prep_a),("b",B.prep_b)):
            t,m,s,q=p(*cs["K"]); r=B._row(t,m,s,event_id=f"{k}_{e}_K{v}",kind=k,src="ml" if e.startswith("ev-") else "binml",group=e); o.append({**r,"e":e,"ver":v,"info":info,"flare":B.flare_features(t,m,s),"run":B.longest_run(t,m,s)})
    except Exception as x: return [dict(e=e,kind=k,error=repr(x)[:200])]
    return o
if __name__=="__main__":
    if not os.path.exists(POOL): print(N.pool(Path("/tmp/vet/roman11"),["wfi16","wfi18"],Path(POOL)),flush=True)
    T=pd.read_csv(B.TARGETS); J=[x for x in B.jobs() if x[1].startswith("ev-") or (x[0]=="single" and int(x[1])<1000) or (x[0]=="flat" and int(x[1])<400) or (x[0]=="bstar" and int(x[1])<400)]
    with mp.get_context("spawn").Pool(2,B._init,(W,POOL,"/tmp/binml/repo")) as p, open(OUT,"w") as f:
        for i,r in enumerate(p.imap_unordered(work,J,chunksize=4),1):
            for x in r: f.write(json.dumps(x)+"\n")
            if i%200==0: print(i,len(J),flush=True)
    s=T.set_index("event_id").s
    def lab(rows):
        g=[r for r in rows if "cut" in r]; o=[]
        for v in "ab":
            q=[r for r in g if r["ver"]==v]; t=B.chain(q)[1] if v=="a" else B.v1_3.tiers(B.frame(q)[0].join(pd.DataFrame([r["flare"] for r in q])),[r["run"] for r in q]); o.append(pd.DataFrame(dict(k=[r["kind"] for r in q],e=[r["e"] for r in q],v=v,t=np.asarray(t,object))))
        d=pd.concat(o); d["s"]=d.e.map(s); d["w"]=d.t.isin([*B.T.CANDIDATES,B.H.HEAVY]); d["c"]=d.t.isin(B.T.CANDIDATES); return d
    new=[json.loads(l) for l in open(OUT)]; print("hata",sum("error" in r for r in new)); ids={(r["kind"],r["e"]) for r in new}
    old=[r for r in map(json.loads,open(W+"/test12.jsonl")) if r.get("md")=="K" and (r["kind"],r["e"]) in ids]
    for n,d in(("test12 (wfi10-18)",lab(old)),("örtüşmeyen (wfi16+18)",lab(new))):
        for g,q,c in(("geniş",(d.k=="planet")&(d.s>=2.5),"w"),("yakın",(d.k=="planet")&(d.s<2.5),"w"),("serbest",d.k=="free","c"),("single",d.k=="single","c"),("bstar",d.k=="bstar","c"),("flat",d.k=="flat","c")):
            x=d[q].pivot(index="e",columns="v",values=c).astype(bool); print(n,g,len(x),"1.2",B.rate(x.a)[2:],"1.3",B.rate(x.b)[2:],"fark",B.paired(x.a,x.b))
    print("TAMAM")
