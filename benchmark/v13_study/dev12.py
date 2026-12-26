import sys,os,json,subprocess,shutil,time; sys.path.insert(0,"/tmp/run4"); os.chdir("/tmp/run4")
import pandas as pd
from pathlib import Path
from benchmark import aethra_compare as C
if __name__=="__main__":
    W=Path("/tmp/vet/dev12"); shutil.rmtree(W,ignore_errors=True); W.mkdir(); os.symlink("/tmp/vet/end_test9",W/"curves")
    t=pd.read_csv("benchmark/microlens_targets_end.csv"); p=t[(t.kind=="planet")&(t.s>=2.5)].sample(150,random_state=12); f=t[t.kind=="free"].sample(50,random_state=12)
    pd.concat([p,f]).to_csv(C.TARGETS,index=False)
    if not C.PLAN.exists(): C.PLAN.write_text("deneme")
    C.main(["--freeze"]); C.N_FLAT=30; b=sys.argv[1]
    for x in (["--make","--pool","/tmp/vet/roman11/pool.npz","--binml",b],):
        s=time.time(); C.main([*x,"--work",str(W)]); print(x[0],time.time()-s,flush=True)
    s=time.time(); subprocess.run(["/tmp/rt2/aeth/v/bin/python","benchmark/aethra_run.py",str(W/"lc"),str(W/"aethra.jsonl")],check=True); print("aethra",time.time()-s,flush=True)
    s=time.time(); C.main(["--chain","--work",str(W)]); print("chain",time.time()-s,flush=True)
    s=time.time(); d,e=C.table(W,2); d.to_pickle("/tmp/rt2/dev12.pkl"); print("table",time.time()-s,len(d)); print(json.dumps(C.score(d,e),ensure_ascii=False,indent=1)); open("/tmp/rt2/dev12.done","w").write("1")
