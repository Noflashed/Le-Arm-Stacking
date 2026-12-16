"""Invariants and sensor-to-motion regression tests for difficult arrangements."""
import hashlib
import unittest
import numpy as np
import mujoco as mj
from sensors import ROOT, model, WIDTH, HEIGHT
from edge import EdgeTrial, BASELINE, clearance, plans, stable, frozen_weights


class PlannerTests(unittest.TestCase):
    def test_baseline(self):
        original = (BASELINE/'step_100000.zip').read_bytes()
        self.assertEqual(hashlib.sha256(original).hexdigest(),
                         '8ee04c13550eeca6d44bc968581da6f4b2a6272db8d1ba51ffb9c4ff7a1bd157')
        self.assertEqual(original,(ROOT/'ppo_run/step_100000.zip').read_bytes())

    def test_rotated_grip(self):
        p = np.array([.10,.11])
        others = [(p+[0,.040],0.)]
        self.assertLess(clearance(p,0,others),0.)
        self.assertGreater(clearance(p,np.pi/2,others),.002)
        self.assertTrue(plans({0:(p,0.),1:others[0]}))

    def test_blocked(self):
        p = np.array([.10,.11])
        options = plans({0:(p,0.),1:(p+[0,.040],0.),2:(p+[.04,0],0.)})
        self.assertFalse(any(i==0 for _,i,_ in options))

    def test_stability(self):
        centre = np.array([.129,0])
        self.assertTrue(stable([centre,centre+[0,.003]]))
        self.assertFalse(stable([centre,centre+[0,.014]]))


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()
        cls.weights = frozen_weights()

    def test_recoveries(self):
        with mj.Renderer(self.m,HEIGHT,WIDTH) as eye:
            for case,event in [('cluster','Separate'),('restricted','Nudge'),('moving','Corrected'),
                               ('miss','Grip lost'),('slip','Grip lost'),('partial','Recognised'),
                               ('fallen','Recover'),('unstable',None)]:
                with self.subTest(case=case):
                    t=EdgeTrial(self.m,eye,84000,case)
                    result=t.run(self.weights)
                    if event is None:
                        self.assertEqual(result,'unstable tower')
                        self.assertEqual(len(t.order),2)
                    else:
                        self.assertEqual(result,'pass')
                        self.assertIn(event,' '.join(t.events))
                        self.assertEqual(sorted(t.order),[0,1,2])
                        self.assertLess(t.relative,.003)
                        self.assertFalse(t.collision)
