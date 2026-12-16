"""Difficult layouts and controlled disturbances. Only the fixture and scorer know cube poses."""
import numpy as np
import mujoco as mj

CASES = ('normal','touching','cluster','restricted','shift','moving','miss','slip',
         'noise','partial','fallen','unstable')
PROBS = [.15,.15,.10,.10,.10,.10,.05,.05,.05,.05,.05,.05]


COMBOS = ('fallen+noise','fallen+miss','fallen+slip','shift+fallen',
          'moving+fallen','touching+fallen','cluster+fallen+noise',
          'restricted+fallen+miss','partial+fallen','moving+miss+noise',
          'touching+slip+shift','restricted+moving+noise','cluster+miss+noise',
          'partial+slip','shift+noise','slip+unstable')


def setup(t,seed,case):
    rng = np.random.default_rng(seed+39281)
    t.case = case
    t.direction = rng.choice([-1,1])
    t.faults = set(case.split('+'))
    t.injected = set()
    if not t.faults.issubset(CASES):
        raise ValueError(case)
    case = next((name for name in ('touching','restricted','cluster','partial') if name in t.faults),case)
    def cube(i,xy,a,z=.020):
        t.d.qpos[7+7*i:14+7*i] = [*xy,z,np.cos(a/2),0,0,np.sin(a/2)]
    if case in ('touching','restricted','cluster'):
        a = t.direction*rng.uniform(.83,1.16)
        v = np.array([np.cos(a),np.sin(a)])
        tangent = np.array([-v[1],v[0]])
        ids = rng.permutation(3)
        gap = rng.uniform(.012,.014) if case=='restricted' else 0.
        count = 3 if case=='cluster' else 2
        centre = rng.uniform(.134,.153)*v
        for j in range(count):
            cube(ids[j],centre+(j-(count-1)/2)*(.04+gap)*tangent,a)
        if count==2:
            cube(ids[2],rng.uniform(.133,.165)*v*[1,-1],rng.uniform(-1,1))
    if case=='partial':
        cube(0,[.129,0],0)
    if 'noise' in t.faults:
        t.mount_error = t.direction*rng.uniform(.002,.004)
    mj.mj_forward(t.m,t.d)


def disturbance(t,index,when):
    name = {('after',1):'shift',('carry',1):'moving'}.get((when,index))
    if when=='after' and index==2:
        name = 'unstable' if 'unstable' in t.faults else 'fallen'
    if name not in t.faults or name in t.injected:
        return
    if name in ('moving','shift'):
        t.d.qpos[8+7*t.order[0]] += t.direction*(.0035 if name=='moving' else .003)
    elif name=='unstable':
        t.d.qpos[8+7*t.order[-1]] += t.direction*.014
    else:
        j = t.order[-1]
        t.d.qvel[7+6*j+1] = t.direction*.78
        t.d.qvel[7+6*j+2] = .14
    t.injected.add(name)
    mj.mj_forward(t.m,t.d)
