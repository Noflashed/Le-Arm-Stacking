"""V4 physical and sensing perturbations, deterministic suite and recovery curriculum."""
from collections import deque
import json
import math
import numpy as np
import mujoco as mj
from edge import EdgeTrial, surface
from scenarios import COMBOS
from sensors import UnreachablePose, ROOT, sonar, scan_pose, detect

RUN = ROOT/'v4'
BASE = RUN/'baselines/combo_run/step_100000.zip'
CATEGORIES = dict(normal=150,cluster=150,access=100,fallen=100,grip=100,
                  sensors=100,mechanics=100,foam=100,combined=100)
CASES = dict(normal=['normal'],cluster=['cluster','touching'],access=['restricted','partial'],
             fallen=['fallen'],grip=['miss','slip'],sensors=['noise'],mechanics=['normal'],
             foam=['normal'],combined=COMBOS)


def specification(seed,category,variation=0,case=None):
    rng=np.random.default_rng([seed,variation,917])
    physical=category in ('foam','combined')
    sensing=category in ('sensors','combined')
    mechanical=category in ('mechanics','combined')
    def stress(limit):
        return float(limit*rng.random()**3)
    return dict(seed=int(seed),variation=int(variation),category=category,
        case=case or str(rng.choice(CASES[category])),
        blind=bool(rng.integers(2)),edge_mm=float(rng.uniform(38,42) if physical else 40),
        grams=float(rng.uniform(1,10) if physical else rng.uniform(2.6,3.4)),
        friction=float(rng.uniform(.45,1.45) if physical else rng.uniform(.85,1.05)),
        soft_ms=float(rng.uniform(5,13) if physical else 8),
        light=float(rng.uniform(.4,1.5) if sensing else rng.uniform(.85,1.08)),
        dropout=float(rng.uniform(.05,.26) if sensing else 0),
        lag_ms=int(rng.integers(1,251) if sensing else 0),
        range_mm=float(rng.uniform(2,10) if sensing else 1),
        camera_mm=float(rng.uniform(-5,5) if sensing else rng.uniform(-1,1)),
        tilt_deg=stress(5)*int(rng.choice([-1,1])) if sensing else 0.,
        servo_deg=(rng.uniform(-1,1,5)*stress(3 if mechanical else .10)).tolist(),
        play_deg=stress(2 if mechanical else .04),
        flex_mm=stress(3 if mechanical else .1),speed=float(rng.uniform(.8,1.2) if mechanical else 1))


def suite(start=7000000):
    specs=[]
    for cat,n in CATEGORIES.items():
        for i in range(n):
            specs.append(specification(start+len(specs),cat,case=CASES[cat][i%len(CASES[cat])]))
    np.random.default_rng(435).shuffle(specs)
    return specs


def write_suite():
    RUN.mkdir(exist_ok=True)
    file=RUN/'benchmark.jsonl'
    if not file.exists():
        file.write_text(''.join(json.dumps(s)+'\n' for s in suite()))
    return [json.loads(line) for line in file.read_text().splitlines()]


def weights():
    folder=RUN/'baselines/baseline_100k'
    with np.load(folder/'grasp.npz') as f:
        return dict(f,drift=np.load(folder/'release.npy'))


class Camera:
    def __init__(self,eye,trial):
        self.eye,self.t=eye,trial

    def update_scene(self,d,camera):
        # Optical-axis calibration error is visible in RGB but unknown to the controller.
        mat=d.camera(camera).xmat.reshape(3,3)
        old=mat.copy()
        a=math.radians(self.t.spec['tilt_deg'])
        c,s=math.cos(a),math.sin(a)
        try:
            mat[:]=old@np.array([[1,0,0],[0,c,-s],[0,s,c]])
            self.eye.update_scene(d,camera=camera)
        finally:
            mat[:]=old

    def render(self):
        t=self.t
        rgb=self.eye.render()
        # Discard dropped/stale observations and reacquire before moving.
        for _ in range(3):
            if t.noise.random()>=t.spec['dropout']:
                return np.clip(rgb.astype(np.float32)*t.spec['light'],0,255).astype(np.uint8)
            t.rejected+=1
            t.wait_sensor(.035)
        return np.zeros_like(rgb)


class RobustTrial(EdgeTrial):
    def __init__(self,m,eye,spec):
        self.spec=spec
        self.noise=np.random.default_rng([spec['seed'],spec['variation'],741])
        edge=spec['edge_mm']/1000
        mass=spec['grams']/1000
        for i in range(3):
            gid=m.geom(f'block{i}').id
            bid=m.geom_bodyid[gid]
            m.geom_size[gid,:]=edge/2
            m.geom_aabb[gid,3:]=edge/2
            m.geom_rbound[gid]=math.sqrt(3)*edge/2
            m.geom_friction[gid,0]=spec['friction']
            m.geom_solref[gid,0]=spec['soft_ms']/1000
            m.body_mass[bid]=mass
            m.body_inertia[bid]=mass*edge**2/6
        mj.mj_setConst(m,mj.MjData(m))
        super().__init__(m,Camera(eye,self),spec['seed'],spec['case'])
        self.edge_size=edge
        self.grip_gap=edge/2-.00035
        self.blind=spec['blind']
        self.mount_error=spec['camera_mm']/1000
        # Keep initial neighbours touching even for nonstandard edges.
        pts=self.d.qpos[7:].reshape(3,7)
        pts[:,2]=edge/2
        if self.faults.intersection(('cluster','touching','restricted')):
            for k in range(3):
                for j in range(k):
                    delta=pts[k,:2]-pts[j,:2]
                    dist=np.linalg.norm(delta)
                    if .039<dist<.055:
                        pts[k,:2]+=delta/dist*(edge-.040)
        if spec['variation']:
            a=self.noise.uniform(-.012,.012)
            for p in pts:
                if np.linalg.norm(p[:2]-[.129,0])>.04:
                    p[:2]=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@p[:2]
        mj.mj_forward(m,self.d)
        self.targets[:,2]=edge*np.arange(.5,3.5)
        self.offset=np.deg2rad(spec['servo_deg'])
        self.dead=math.radians(spec['play_deg'])/2
        self.motor=self.d.ctrl[:5].copy()
        self.rejected=0
        self.gap_checks=0
        self.buffer=deque(maxlen=16)
        self.travel=0.
        self.confidence={}
        self.last_time=-1.

    def run(self,weights):
        try:
            return super().run(weights)
        except UnreachablePose as exc:
            self.events.append(str(exc))
            return 'outside workspace'

    def drive(self):
        ctrl=self.d.ctrl
        # Play operator retains the last motor position across direction reversals.
        q=ctrl[:5]
        np.maximum(self.motor,q-self.dead,out=self.motor)
        np.minimum(self.motor,q+self.dead,out=self.motor)
        q[:]=self.motor+self.offset
        q[1]+=self.spec['flex_mm']*.005*min(1.,self.pose[1]/.18)

    def move(self,seconds,end,scoring=False):
        self.travel+=float(np.linalg.norm(np.asarray(end)[:3]-self.pose[:3]))
        duration=seconds if scoring or np.array_equal(end,self.pose) else seconds/self.spec['speed']
        super().move(duration,end,scoring)

    def wait_sensor(self,seconds):
        # No extra PPO decisions while waiting at a stationary scan pose.
        residual=self.residual
        self.residual=None
        try:
            self.move(seconds,self.pose)
        finally:
            self.residual=residual

    def range_reading(self):
        now=self.d.time
        if now-self.last_time>=.015:
            v=sonar(self.m,self.d,self.noise)
            if self.noise.random()<self.spec['dropout']:
                v=np.nan
                self.rejected+=1
            else:
                v+=self.noise.uniform(-1,1)*max(0,self.spec['range_mm']-1)/1000
            self.buffer.append((now,v))
            self.last_time=now
        for stamp,value in reversed(self.buffer):
            if stamp<=now-self.spec['lag_ms']/1000+1e-7:
                return value
        return np.nan

    def grip_ok(self):
        if not self.blind:
            return super().grip_ok()
        self.gap_checks+=1
        # Encoder evidence of an obstruction between closing jaws, no force channel.
        gap=float(sum(self.d.qpos[5:7]))
        return 2*self.grip_gap+.000025<gap<self.edge_size+.001

    def inspect(self):
        for _ in range(2):
            reason=super().inspect()
            if reason not in ('unverified face','range uncertain','height uncertain'):
                return reason
            self.rejected+=1
            self.wait_sensor(.10+self.spec['lag_ms']/1000)
        return reason

    def face(self,layer,held=False):
        self.wait_sensor(self.spec['lag_ms']/1000+.015)
        for _ in range(3):
            item=surface(self,layer,held)
            if item is not None:
                return item
            self.rejected+=1
            self.wait_sensor(.04)
        return None

    def scan(self,angles,found):
        for yaw,radius in angles:
            self.move(.35,scan_pose(yaw,radius))
            self.move(.08+self.spec['lag_ms']/1000,self.pose)
            def read():
                self.renderer.update_scene(self.d,camera='wrist')
                return dict(detect(self.renderer.render(),self.m,self.d,self.range_reading(),self.mount_error))
            first=read()
            if not first:
                continue
            self.wait_sensor(.025)
            second=read()
            for i,item in second.items():
                if i not in first or np.linalg.norm(first[i][1]-item[1])>.002:
                    self.rejected+=1
                    continue
                score=.7+.15*int(item[-1])+.15*max(0,1-max(item[0],0)/40)
                if i not in found or item[0]<found[i][0]:
                    found[i]=item
                    self.confidence[i]=score
        self.echoes=sum(v[-1] for v in found.values())
        return found


if __name__=='__main__':
    print(len(write_suite()))
