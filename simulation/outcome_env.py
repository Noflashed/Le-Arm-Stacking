"""Experimental reward for a separate PPO run. Never writes V4 checkpoints or failures."""
import math
import numpy as np
from robust_env import RobustEnv, RobustTrial, metrics


class StackScore:
    """Use changes in achieved progress so holding still cannot accumulate bonuses."""
    def __init__(self):
        self.previous = 0.

    def update(self, t, outcome=None):
        # The virtual placement load is a peak, not a per-step measurement.
        # Retain the old 45 mN reference as a simulation tuning parameter.
        load = float(np.clip((max(t.peak) - .045) / .055, 0., 1.))
        cost = 2 * load + .25 * min(t.retries, 3) + 3 * bool(t.collision)
        if outcome == 'pass':
            # Scored after the five-second hold, with adjacent-layer error in metres.
            score = 12 + 3 * max(0., 1 - t.relative / .003) - cost
        elif outcome is not None:
            stop = metrics(t, outcome)['stop']
            score = -cost if stop else -10 - cost
        else:
            progress = 1.5 * min(3, len(t.order))
            c = t.residual
            if c.active and 4 <= c.index <= 10:
                cube = t.d.xpos[-3 + t.active_cube]
                if c.index <= 7 and cube[2] > .035:
                    progress += .5
                if c.index >= 8:
                    # Reward alignment to the updated support, including variable cube sizes.
                    goal = np.r_[c.goal, c.z + t.edge_size / 2]
                    progress += math.exp(-np.linalg.norm(cube - goal) / .002)
            score = progress - cost
        delta = score - self.previous
        self.previous = score
        return delta


class OutcomeEnv(RobustEnv):
    """Same observations, actions and controller as V4. Fixed scenes optional for paired checks."""
    def __init__(self,record=False):
        super().__init__(record=record)

    def make_trial(self, options):
        self.score = StackScore()
        if 'spec' not in options:
            return super().make_trial(options)
        self.spec = options['spec']
        self.layout = self.spec['seed']
        self.source, self.parent, self.actions = 'audit', None, []
        return self.trial_type(self.m, self.eye, self.spec)

    def step(self, action):
        obs, old, done, truncated, info = super().step(action)
        info['original_reward'] = old
        reward = self.score.update(self.trial, info.get('outcome'))
        return obs, reward, done, truncated, info
