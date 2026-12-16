"""V5 sensing and recovery, with independent checkpoints and replay data."""
import json
import hashlib
import numpy as np
from robust import ROOT, RobustTrial, Camera, surface, weights
from robust_env import failure_trial as replay
from outcome_env import OutcomeEnv
from sensors import OPEN

RUN=ROOT/'v5'
TRAIN=RUN/'training'
FAILURES=RUN/'failures'
BASE=RUN/'baselines/v4/best.zip'


def verify_base():
    digest=hashlib.sha256(BASE.read_bytes()).hexdigest()
    if digest != json.loads(BASE.with_suffix('.json').read_text())['model']:
        raise ValueError('Frozen winner checksum mismatch')
    return digest


class ExposureCamera(Camera):
    def render(self):
        rgb=super().render()
        # Gain from measured image intensity only. Leave missing frames black.
        peak=int(rgb.max())
        if 0 < peak < 190:
            return np.clip(rgb.astype(np.float32)*min(2.5,215/peak),0,255).astype(np.uint8)
        return rgb


def robust_distance(samples):
    values=np.asarray(samples)
    values=values[np.isfinite(values)]
    if len(values)<12:
        return np.nan
    # Reject competing surfaces, then trim the noisy tails of the dominant return.
    core=np.sort(values[np.abs(values-np.median(values))<=.013])
    if len(core)<max(12,.75*len(values)):
        return np.nan
    n=len(core)//8
    return float(core[n:-n].mean())


class RecoveryTrial(RobustTrial):
    def __init__(self,m,eye,spec):
        super().__init__(m,eye,spec)
        self.renderer=ExposureCamera(eye,self)
        self.missed=None

    def filtered_distance(self):
        # Reset at rest. A fixed 25 ms cadence exceeds the simulated sampling
        # interval and the 16-entry buffer spans the full 250 ms delay.
        self.buffer.clear()
        self.last_time=-1.
        samples=[]
        for _ in range(50):
            self.wait_sensor(.025)
            value=self.range_reading()
            if np.isfinite(value):
                samples.append(value)
            if len(samples)>=16 and np.ptp(samples)<.006:
                break
            if len(samples)>=30:
                break
        return robust_distance(samples)

    def face(self,layer,held=False):
        self.wait_sensor(.03)
        seen=[]
        for _ in range(5):
            item=surface(self,layer,held)
            if item is not None:
                i,p=item
                for j,q in seen:
                    if i==j and np.linalg.norm(p-q)<.002:
                        return i,(p+q)*.5
                seen.append(item)
            self.wait_sensor(.035)
        self.rejected+=1
        return None

    def recover_views(self,expected):
        if expected.issubset(self.found):
            return
        self.note('Rescan missing colours')
        self.scan([(a,.138) for a in np.linspace(-1.52,1.52,23)],self.found)
        if not expected.issubset(self.found):
            self.scan([(a,.101) for a in np.linspace(1.52,-1.52,23)],self.found)
        if self.rebuilding and not expected.issubset(self.found):
            self.note('Search beyond pickup zone')
            # Use the same noisy two-frame detector for displaced cubes.
            self.scan([(a,.165) for a in np.linspace(1.48,-1.48,19)],self.found)
            self.move(.7,(-1.48,.125,.105,0,OPEN))

    def lift(self,i,xy,a,roll,goal,z,drift):
        ok=super().lift(i,xy,a,roll,goal,z,drift)
        self.missed=None if ok else (i,roll)
        return ok

    def choose_plan(self,options):
        if self.missed:
            i,roll=self.missed
            for candidate in options:
                if candidate[1]==i and abs(candidate[2]-roll)>1.0:
                    self.note('Retry alternate clear grasp')
                    return candidate
            for candidate in options:
                if candidate[1]!=i:
                    self.note('Reorder after missed grasp')
                    return candidate
        return options[0]


class RecoveryEnv(OutcomeEnv):
    failures=FAILURES
    train_dir=TRAIN
    trial_type=RecoveryTrial


def failure_trial(m,eye,name):
    return replay(m,eye,name,FAILURES,RecoveryTrial)
