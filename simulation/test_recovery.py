import unittest
from types import SimpleNamespace
import numpy as np
from recovery import (RecoveryTrial,RecoveryEnv,robust_distance,BASE,TRAIN,
                      FAILURES,verify_base)
from robust_env import TRAIN as OLD_TRAIN, FAILURES as OLD_FAILURES
from outcome_env import StackScore


class RecoveryTests(unittest.TestCase):
    def test_paths(self):
        self.assertNotEqual(OLD_TRAIN,TRAIN)
        self.assertNotEqual(OLD_FAILURES,FAILURES)
        self.assertEqual(RecoveryEnv.trial_type,RecoveryTrial)
        self.assertEqual(RecoveryEnv.train_dir,TRAIN)
        self.assertEqual(verify_base(),'02580e8c67171c3c7dfb4b91604b0ef425fca23f5c63dd0d9f3b075d14ddda1a')

    def test_filter(self):
        self.assertTrue(np.isnan(robust_distance([np.nan]*20+[.1]*11)))
        self.assertTrue(np.isnan(robust_distance([.14]*14+[.1]*16)))
        self.assertAlmostEqual(robust_distance([np.nan,.3,.31]+list(np.linspace(.09,.11,25))),.10)

    def test_stationary_delay(self):
        from unittest.mock import patch
        from collections import deque
        t=object.__new__(RecoveryTrial)
        t.buffer=deque([(0,.2)],maxlen=16)
        t.d=SimpleNamespace(time=0.)
        t.m=None
        t.rejected=0
        t.noise=np.random.default_rng(182)
        t.spec=dict(dropout=.25,range_mm=9,lag_ms=250)
        t.wait_sensor=lambda delay:setattr(t.d,'time',t.d.time+delay)
        with patch('robust.sonar',return_value=.1):
            self.assertAlmostEqual(t.filtered_distance(),.1,delta=.003)
            self.assertGreaterEqual(t.d.time,.625)
        t.spec['dropout']=1.
        with patch('robust.sonar',return_value=.1):
            self.assertTrue(np.isnan(t.filtered_distance()))

    def test_alternate(self):
        t=object.__new__(RecoveryTrial)
        t.events=[]
        t.missed=(1,.8)
        self.assertEqual(t.choose_plan([(3,1,.8),(2,1,-.77),(1,2,.2)]),(2,1,-.77))
        self.assertEqual(t.choose_plan([(3,1,.8),(1,2,.2)]),(1,2,.2))
        self.assertEqual(t.choose_plan([(3,1,.8)]),(3,1,.8))

    def test_score(self):
        t=SimpleNamespace(peak=[.1],retries=2,collision=False,order=[1,2],
                          residual=SimpleNamespace(active=False),relative=.001)
        score=StackScore()
        start=score.update(t)
        self.assertEqual(score.update(t),0)
        self.assertAlmostEqual(start+score.update(t,'pass'),11.5)
