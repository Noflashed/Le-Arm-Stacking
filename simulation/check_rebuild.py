from rebuild import *
from robust import write_suite
import compare_scans as c
from ppo_play import attach
from robust_env import metrics
from concurrent.futures import ProcessPoolExecutor

def run(s):
    t=RebuildTrial(c.m,c.eye,s)
    attach(t,c.agent)
    row=metrics(t,t.run(c.w))
    print(s['seed'],row['outcome'],row['alignment_mm'],row['seconds'],row['events'],flush=True)
    return dict(seed=s['seed'],**row)

if __name__=='__main__':
    cases={s['seed']:s for s in write_suite()}
    with ProcessPoolExecutor(max_workers=3,initializer=c.setup) as pool:
        rows=list(pool.map(run,[cases[i] for i in (7000901,7000939,7000401,7000402,7000902)]))
    (RUN/'development.json').write_text(json.dumps(rows,indent=2))
