"""Paired diagnostic outside the training, validation and benchmark seeds."""
from concurrent.futures import ProcessPoolExecutor
from recovery import RecoveryTrial, BASE, RUN, verify_base, weights
from robust import RobustTrial, specification
from scenarios import COMBOS
from ppo_play import load_agent, attach
from sensors import model, HEIGHT, WIDTH
import mujoco as mj
import json


def setup():
    global m, eye, agent, w
    m=model()
    eye=mj.Renderer(m,HEIGHT,WIDTH)
    agent=load_agent(BASE)
    w=weights()


def compare(job):
    idx,case=job
    s=specification(5300000+idx,'combined',case=case)
    row=dict(case=case,seed=s['seed'])
    for key,trial in [('v4',RobustTrial),('v5',RecoveryTrial)]:
        t=trial(m,eye,s)
        attach(t,agent)
        row[key]=t.run(w)
        row[key+'_events']=t.events
    return row


if __name__=='__main__':
    verify_base()
    with ProcessPoolExecutor(max_workers=3,initializer=setup) as pool:
        results=list(pool.map(compare,enumerate(COMBOS)))
    (RUN/'paired.json').write_text(json.dumps(results,indent=2))
    for key in ('v4','v5'):
        print(key,sum(r[key]=='pass' for r in results),len(results))
