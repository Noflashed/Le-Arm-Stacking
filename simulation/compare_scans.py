from adaptive import *
from ppo_play import load_agent,attach
from robust_env import metrics
from sensors import model,HEIGHT,WIDTH
import mujoco as mj
import json
from concurrent.futures import ProcessPoolExecutor


def setup():
    global m,eye,agent,w
    verify_base()
    m=model()
    eye=mj.Renderer(m,HEIGHT,WIDTH)
    agent=load_agent(BASE)
    w=weights()


def run(spec):
    result={'seed':spec['seed']}
    for cls in (AdaptiveTrial,MeasuredTrial):
        t=cls(m,eye,spec)
        attach(t,agent)
        row=metrics(t,t.run(w))
        row.update(views=t.scan_count,scan=round(t.scan_seconds,2),yaw=round(t.yaw_distance,2))
        result[cls.__name__]=row
    return result


if __name__=='__main__':
    cases={s['seed']:s for s in write_suite()}
    seeds=[7000957,7000939,7000000,7000170]+[7000000+n for n in (1,2,3,4,151,152,301,302,401,402,501,502,601,602,701,702,801,802,901,902)]
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3,initializer=setup) as pool, (OUT/'pairs.jsonl').open('w') as f:
        for row in pool.map(run,[cases[i] for i in seeds]):
            f.write(json.dumps(row)+'\n')
            f.flush()
            print(row['seed'],*[str((r['outcome'],r['seconds'],r['views'])) for r in list(row.values())[1:]],flush=True)
