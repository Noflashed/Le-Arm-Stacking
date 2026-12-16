"""Adaptive recovery with a separate PPO run and frozen V5 policy."""
import hashlib
import json
import numpy as np
from adaptive import AdaptiveTrial,AdaptiveEnv,ROOT,weights
from robust_env import failure_trial as replay, Curriculum
from robust import specification
from scenarios import COMBOS

RUN=ROOT/'v6'
TRAIN=RUN/'training'
FAILURES=RUN/'failures'
BASE=RUN/'baselines/v5/best.zip'


def verify_base():
    digest=hashlib.sha256(BASE.read_bytes()).hexdigest()
    if digest!=json.loads(BASE.with_suffix('.json').read_text())['model']:
        raise ValueError('Frozen V5 winner checksum mismatch')
    return digest


class RebuildTrial(AdaptiveTrial):
    def inspect(self):
        previous=set(self.order)
        reason=super().inspect()
        if reason:
            return reason
        missing=previous.difference(self.order)
        if missing:
            # A fallen cube is unlikely to be at its original table location.
            for i in missing:
                self.memory.pop(i,None)
                self.last_view.pop(i,None)
                self.hints.pop(i,None)
            self.missed=None
            self.rebuilding=True
            self.note('Fall detected - checking support')
            if self.order:
                self.wait_sensor(.18)
                confirmation=self.face(len(self.order))
                if (confirmation is None or confirmation[0]!=self.order[-1] or
                    np.linalg.norm(confirmation[1]-self.centres[-1])>.002):
                    return 'unverified face'
                self.centres[-1]=(confirmation[1]+self.centres[-1])*.5
            self.note('Find displaced cube')
        return None

    def placement_target(self,goal):
        # A single oblique top-face estimate can compound lateral error.
        # Limit correction to half the displacement toward the surviving base.
        if not self.rebuilding or len(self.centres)<2:
            return goal
        delta=self.centres[0]-goal
        distance=np.linalg.norm(delta)
        if distance<.001:
            return goal
        self.note('Align over rebuilt support')
        return goal+delta*min(.5,.0018/distance)


class FallCurriculum(Curriculum):
    def draw(self,focus=False):
        if not focus and self.rng.random()<.2:
            seed=int(self.rng.integers(3000000,5000000))
            if self.rng.random()<.5:
                return 'fall',specification(seed,'fallen'),None
            case=str(self.rng.choice([case for case in COMBOS if 'fallen' in case]))
            return 'fall_combo',specification(seed,'combined',case=case),None
        return super().draw(focus)


class RebuildEnv(AdaptiveEnv):
    def make_trial(self,options):
        if self.curriculum is None or self.curriculum.rng is not self.np_random:
            self.curriculum=FallCurriculum(self.np_random,self.failures)
        return super().make_trial(options)

    trial_type=RebuildTrial
    failures=FAILURES
    train_dir=TRAIN


def failure_trial(m,eye,name):
    return replay(m,eye,name,FAILURES,RebuildTrial)
