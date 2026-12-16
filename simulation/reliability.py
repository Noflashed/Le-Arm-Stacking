"""Independent validation, selection and resumable held-out evaluation on Windows."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import shutil
import time
import numpy as np
import mujoco as mj
from robust import RUN,BASE,CATEGORIES,RobustTrial,specification,weights,write_suite
from robust_env import TRAIN,metrics
from ppo_play import attach,load_agent
from sensors import model,HEIGHT,WIDTH

OUT=RUN/'evaluation'


def replace(temp,dest):
    for attempt in range(80):
        try:
            os.replace(temp,dest)
            return
        except PermissionError:
            if attempt==79:
                raise
            time.sleep(.05)


def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    replace(temp,path)


def rows(path):
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def validation():
    specs=[]
    for category in CATEGORIES:
        for j in range(4):
            s=specification(6000000+len(specs),category)
            s['blind']=bool(j%2)
            specs.append(s)
    return specs


def use_recovery(mode=True):
    global RUN, BASE, TRAIN, OUT, RobustTrial
    if mode=='route':
        from route import RUN, BASE, TRAIN, RouteTrial as RecoveryTrial, verify_base
    elif mode=='motion':
        from motion import RUN, BASE, TRAIN, MotionTrial as RecoveryTrial, verify_base
    elif mode=='rebuild':
        from rebuild import RUN, BASE, TRAIN, RebuildTrial as RecoveryTrial, verify_base
    else:
        from recovery import RUN, BASE, TRAIN, RecoveryTrial, verify_base
    verify_base()
    OUT=RUN/'evaluation'
    RobustTrial=RecoveryTrial


def setup_worker(recovery=False):
    if recovery:
        use_recovery(recovery)
    global M,EYE,WEIGHTS,agents
    M=model()
    EYE=mj.Renderer(M,HEIGHT,WIDTH)
    WEIGHTS=weights()
    agents={}


def run_case(job):
    path,spec=job
    if path not in agents:
        agents.clear()
        agents[path]=load_agent(path)
    trial_type=RobustTrial
    if RUN.name=='v8' and path==str(BASE):
        from motion import MotionTrial
        trial_type=MotionTrial
    t=trial_type(M,EYE,spec)
    attach(t,agents[path])
    row=metrics(t,t.run(WEIGHTS))
    row['seed']=spec['seed']
    if hasattr(t,'transit'):
        row.update(planned_segments=t.plans,arc_mm=round(float(t.max_arc)*1000,4),
                   nominal_saved_s=round(float(t.saved_seconds),4))
    if hasattr(t,'reroutes'):
        row.update(reordered=t.reroutes,skipped=t.shortcuts,fused=t.fused,approach_mm=t.heights)
    return row


def summary(data):
    ok=[r for r in data if r['outcome']=='pass']
    stops=sum(r['stop'] for r in data)
    def avg(key):
        return round(float(np.mean([r[key] for r in ok])),4) if ok else None
    return dict(count=len(data),passed=len(ok),stops=stops,failed=len(data)-len(ok)-stops,
                collisions=sum(r['collision'] for r in data),mean_alignment=avg('alignment_mm'),
                worst_alignment=max((r['alignment_mm'] for r in ok),default=None),
                absolute_mm=avg('worst_mm'),mean_peak_mN=avg('peak_mN'),seconds=avg('seconds'),
                retries=sum(r['retries'] for r in data),motion=avg('motion'),
                outcomes=dict(Counter(r['outcome'] for r in data)))


def evaluate(pool,path,specs,name):
    log=OUT/(name+'.jsonl')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=hashlib.sha256(json.dumps(specs,sort_keys=True).encode()).hexdigest()
    data=rows(log)
    if any(r['model']!=digest or r['suite']!=manifest for r in data):
        raise RuntimeError('Refusing to mix different models or suites')
    done={r['seed'] for r in data}
    jobs=[(str(path),s) for s in specs if s['seed'] not in done]
    with log.open('a') as f:
        for row in pool.map(run_case,jobs):
            row.update(model=digest,suite=manifest)
            f.write(json.dumps(row)+'\n')
            f.flush()
            data.append(row)
            if len(data)%5==0 or len(data)==len(specs):
                totals=summary(data)
                totals.update(total=len(specs),name=name,model=digest,suite=manifest,
                              categories={k:summary([r for r in data if r['category']==k]) for k in CATEGORIES})
                save(OUT/(name+'.json'),totals)
                print(name,len(data),len(specs),totals['passed'],flush=True)
    return summary(data)


def rank(value):
    # A failed tower cannot win merely by finishing early with low peak load.
    return [value['passed']+value['stops']-2*value['collisions'],value['passed'],
            -(value['mean_alignment'] or 999),-(value['mean_peak_mN'] or 999)]


def motion_score(control,trial):
    # Guard load and accuracy on matched successes. Check collisions and
    # maximum placement load over every trial, including failures.
    a={r['seed']:r for r in control}
    b={r['seed']:r for r in trial}
    if a.keys()!=b.keys():
        raise ValueError('Mismatched validation layouts')
    same=[i for i in a if a[i]['outcome']==b[i]['outcome']=='pass']
    if not same:
        return None
    def change(key):
        return float(np.mean([b[i][key]-a[i][key] for i in same]))
    old,new=summary(control),summary(trial)
    if (new['passed']<old['passed'] or new['collisions']>old['collisions']
            or new['stops']<old['stops'] or change('peak_mN')>0
            or max(r['peak_mN'] for r in trial)>max(r['peak_mN'] for r in control)
            or change('alignment_mm')>.1):
        return None
    return [new['passed'],-new['collisions'],-change('seconds'),-change('alignment_mm')]


def select(pool):
    specs=validation()
    best=None
    for step in range(0,500001,100000):
        path=TRAIN/f'step_{step}.zip' if step else BASE
        while not path.exists() or path.stat().st_size<1000:
            state=json.loads((TRAIN/'status.json').read_text())
            if state['state']=='paused' or time.time()-state['time']>120:
                return
            time.sleep(10)
        if step:
            time.sleep(.4)
        value=evaluate(pool,path,specs,f'validation_{step}')
        score=rank(value)
        if RUN.name in ('v7','v8'):
            score=motion_score(rows(OUT/'validation_0.jsonl'),rows(OUT/f'validation_{step}.jsonl'))
        if best is None or (score is not None and score>best['score']):
            best=dict(step=step,metrics=value,score=score,model=hashlib.sha256(path.read_bytes()).hexdigest())
            tmp=RUN/'candidate.tmp'
            shutil.copyfile(path,tmp)
            replace(tmp,RUN/'best.zip')
            save(RUN/'best.json',best)
    # Only the locked winner is scored on the held-out suite.
    if best['step']:
        evaluate(pool,RUN/'best.zip',write_suite(),'selected')
    else:
        save(OUT/'same_as_baseline.json',best)


def main(mode,workers,recovery=False):
    if recovery:
        use_recovery(recovery)
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/(mode+'.lock')).open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        with ProcessPoolExecutor(max_workers=workers,initializer=setup_worker,initargs=(recovery,)) as pool:
            if mode=='baseline':
                evaluate(pool,BASE,write_suite(),'baseline')
            else:
                select(pool)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['baseline','select'])
    p.add_argument('--workers',type=int,default=2)
    controller=p.add_mutually_exclusive_group()
    controller.add_argument('--recovery',action='store_true')
    controller.add_argument('--rebuild',dest='recovery',action='store_const',const='rebuild')
    controller.add_argument('--motion',dest='recovery',action='store_const',const='motion')
    controller.add_argument('--route',dest='recovery',action='store_const',const='route')
    args=p.parse_args()
    main(args.mode,args.workers,args.recovery)
