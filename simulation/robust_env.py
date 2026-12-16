"""Failure replay, curriculum and training telemetry for V4."""
import json
import os
import time
import numpy as np
from ppo_env import StackEnv, Residual
from robust import RUN,RobustTrial,weights,specification,CATEGORIES

FAILURES=RUN/'failures'
TRAIN=RUN/'training'


def metrics(t,result):
    return dict(outcome=result,case=t.case,category=t.spec['category'],blind=t.blind,
                collision=bool(t.collision),seconds=round(t.d.time,3),retries=t.retries,
                motion=round(t.travel,4),rejected=t.rejected,peak_mN=round(float(t.peak.max()*1000),3),
                alignment_mm=round(float(t.relative*1000),4) if t.absolute_mm is not None else None,
                worst_mm=round(float(t.absolute_mm),4) if t.absolute_mm is not None else None,
                stop=bool('unstable' in t.faults and result in ('unstable tower','unstable or unknown layers')),
                events=t.events)


class Curriculum:
    def __init__(self,rng,folder):
        self.rng=rng
        self.folder=folder
        self.deck=[]

    def draw(self,focus=False):
        if not self.deck:
            self.deck=list(self.rng.permutation(['random']*6+['replay']*5+['variant']*4+
                                                ['combined']*3+['easy']*2))
        source=str(self.deck.pop())
        if focus and self.rng.random()<.8:
            source=str(self.rng.choice(['replay','variant']))
        if source in ('replay','variant'):
            candidates=sorted(self.folder.glob('*.json'))
            if candidates:
                parent=candidates[int(self.rng.integers(len(candidates)))]
                spec=json.loads(parent.read_text())['spec']
                if not 3000000<=spec['seed']<5000000:
                    raise ValueError('Only training failures can be sampled')
                if source=='variant':
                    spec=specification(spec['seed'],spec['category'],int(self.rng.integers(1,2**31)),spec['case'])
                return source,spec,parent.stem
            source='random'
        category={'combined':'combined','easy':'normal'}.get(source,str(self.rng.choice(list(CATEGORIES))))
        return source,specification(int(self.rng.integers(3000000,5000000)),category),None


class RobustEnv(StackEnv):
    trial_type=RobustTrial
    failures=FAILURES
    train_dir=TRAIN

    def __init__(self,record=True):
        super().__init__()
        self.weights=weights()
        self.record=record
        self.curriculum=None
        self.active_steps=0
        if record:
            self.failures.mkdir(parents=True,exist_ok=True)
            self.train_dir.mkdir(exist_ok=True)

    def make_trial(self,options):
        if self.curriculum is None or self.curriculum.rng is not self.np_random:
            self.curriculum=Curriculum(self.np_random,self.failures)
        self.source,self.spec,self.parent=self.curriculum.draw(self.record and (self.train_dir/'focus').exists())
        self.layout=self.spec['seed']
        self.actions=[]
        return self.trial_type(self.m,self.eye,self.spec)

    def step(self,action):
        self.actions.append(np.array(action,dtype=np.float32))
        self.active_steps+=1
        obs,reward,done,trunc,info=super().step(action)
        if done:
            t=self.trial
            row=metrics(t,info['outcome'])
            if hasattr(t,'transit'):
                row.update(transit_s=round(t.transit,4),nominal_saved_s=round(float(t.saved_seconds),4),
                           max_arc_mm=round(float(t.max_arc)*1000,4),segments=t.plans)
            if hasattr(t,'reroutes'):
                row.update(reordered=t.reroutes,skipped=t.shortcuts,fused=t.fused,approach_mm=t.heights)
            row.update(source=self.source,parent=self.parent,spec=self.spec,
                       step=self.active_steps,decisions=len(self.actions))
            if row['stop']:
                reward=0.
            if self.record:
                if not row['stop'] and not info['is_success']:
                    name=f'{self.active_steps:08d}_{time.time_ns()}'
                    row['failure']=name
                    np.save(self.failures/(name+'.npy'),np.stack(self.actions))
                    tmp=self.failures/(name+'.tmp')
                    tmp.write_text(json.dumps(row))
                    os.replace(tmp,self.failures/(name+'.json'))
                with (self.train_dir/'history.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
        return obs,reward,done,trunc,info


def failure_trial(m,eye,name,folder=FAILURES,trial_type=RobustTrial):
    entry=json.loads((folder/(name+'.json')).read_text())
    actions=iter(np.load(folder/(name+'.npy'),allow_pickle=False))
    t=trial_type(m,eye,entry['spec'])
    t.residual=Residual(lambda *_:next(actions))
    return t
