import json
import hashlib
import unittest
import numpy as np
from unittest.mock import patch
from rebuild import RebuildTrial,RebuildEnv,verify_base,BASE,RUN,FallCurriculum
from adaptive import AdaptiveTrial,AdaptiveEnv
from sensors import ROOT


class RebuildTests(unittest.TestCase):
    def test_frozen_models(self):
        manifest=json.loads((RUN/'baselines/sha256.json').read_text())
        for name,digest in manifest.items():
            if name.endswith('.zip'):
                # Git contains the frozen snapshot. The original worker directory is local.
                archived=RUN/'baselines'/name
                self.assertEqual(hashlib.sha256(archived.read_bytes()).hexdigest(),digest)
                source=RUN.parent/name
                if source.exists():
                    self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),digest)
        self.assertEqual(verify_base(),manifest['v5/best.zip'])
        self.assertNotEqual(AdaptiveEnv.train_dir,RebuildEnv.train_dir)

    def test_rebuild_correction(self):
        t=object.__new__(RebuildTrial)
        t.events=[]
        goal=np.array([.129,.005])
        t.centres=[np.array([.129,0]),goal]
        t.rebuilding=False
        np.testing.assert_array_equal(t.placement_target(goal),goal)
        t.rebuilding=True
        np.testing.assert_allclose(t.placement_target(goal),[.129,.0032])

    def test_missing_layer_invalidates_cache(self):
        t=object.__new__(RebuildTrial)
        t.order=[0,2]
        t.centres=[np.array([.129,0])]
        t.memory,t.last_view,t.hints=({2:'stale'} for _ in range(3))
        t.events=[]
        t.wait_sensor=lambda seconds:None
        t.face=lambda level:None
        with patch.object(AdaptiveTrial,'inspect',side_effect=lambda: setattr(t,'order',[0])):
            self.assertEqual(t.inspect(),'unverified face')
        self.assertTrue(t.rebuilding)
        self.assertFalse(t.memory or t.last_view or t.hints)

    def test_penalties(self):
        t=object.__new__(RebuildEnv)
        t.trial=type('Trial',(),{'d':type('D',(),{'time':50.}), 'yaw_distance':20.})()
        t.prev_cost=0.
        with patch('adaptive.RecoveryEnv.step',return_value=(None,0.,False,False,{})):
            self.assertAlmostEqual(t.step(None)[1],-.37)
            self.assertAlmostEqual(t.step(None)[1],0.)
            t.trial.d.time=1000.
            self.assertAlmostEqual(t.step(None)[1],-.63)
