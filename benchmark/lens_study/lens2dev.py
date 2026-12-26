# Çalışma kaydı: bulut oturumunun yollarıyla (/tmp/...) çalıştığı hâlidir.
import os,sys
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
exec(open("/tmp/rt/setup3.py").read())
import multiprocessing as mp; from benchmark import lensfit_rows as LR
CV=["/tmp/vet/test4","/tmp/vet/heavy_test5","/tmp/vet/heavy_train","/tmp/vet/flare_test6"]
if __name__=="__main__":
    out=sys.argv[1]; which=sys.argv[2]; n=int(sys.argv[3])
    r=pd.DataFrame([json.loads(x) for x in open("/tmp/vet/test8.jsonl")]); d=pd.read_csv("benchmark/microlens_targets_lens.csv").rename(columns={"q":"q0","s":"s0"}).merge(r,on="event_id")
    G={"kayip":d[(d.kind=="planet")&d.star],"yildiz":d[(d.kind=="bstar")&d.star].sample(frac=1,random_state=2),"kalan":d[(d.kind=="planet")&~d.star].sample(frac=1,random_state=2),"yildizkacan":d[(d.kind=="bstar")&~d.star].sample(frac=1,random_state=2)}
    E=list(G[which].event_id[:n]); s=time.time()
    with open(out,"a") as f, mp.get_context("spawn").Pool(2,LR._init,("/tmp/binml/repo",CV)) as p:
        for x in p.imap_unordered(LR._work,E): f.write(json.dumps(x)+"\n"); f.flush()
    print(which,len(E),round(time.time()-s))
