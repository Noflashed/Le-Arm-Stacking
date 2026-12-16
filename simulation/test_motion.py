import unittest
from types import SimpleNamespace
from pathlib import Path
import hashlib,json
import numpy as np
from motion import MotionTrial, MotionEnv, RUN, BASE, verify_base, warm_start, frozen
from reliability import motion_score


class MotionTests(unittest.TestCase):
    def make(self,loaded=False):
        t=object.__new__(MotionTrial)
        t.m=SimpleNamespace(opt=SimpleNamespace(timestep=.001))
        t.pose=np.array([0,.129,.12,0,.019 if loaded else .026])
        t.residual=SimpleNamespace(active=loaded,index=6)
        t.descending=t.collision=False
        t.phase='Scanning table'
        t.order=[]
        t.probe=None
        t.navigator=lambda obs: np.array([1.,1.,1.])
        t.observe_motion=lambda *args:None
        t.plans=t.max_arc=t.changes=t.saved_seconds=t.transit=0.
        return t

    def test_interlocks(self):
        for key,val in [('descending',True),('probe',0),('collision',True),('phase','Pull back blue')]:
            t=self.make()
            setattr(t,key,val)
            self.assertIsNone(t.motion_path(1000,np.array([1.,0,0,0,0]),False))
        t=self.make()
        for delta in ([1,0,0,0,.002],[1,0,-.04,0,0],[1,0,0,0,0,0]):
            self.assertIsNone(t.motion_path(1000,np.array(delta),False))
        for phase in [2,3,4,7,8,9,10]:
            t.residual=SimpleNamespace(active=True,index=phase)
            self.assertIsNone(t.motion_path(1000,np.array([1.,0,0,0,0]),False))

    def test_transit_bounds(self):
        for loaded in (False,True):
            t=self.make(loaded)
            delta=np.array([1.,0,0,0,0])
            poses=np.array([cmd for _,_,cmd in t.motion_path(1000,delta,False)])
            np.testing.assert_allclose(poses[-1],t.pose+delta)
            self.assertTrue(np.all(np.diff(poses[:,0])>=0))
            self.assertLess(len(poses),1000)
            self.assertGreaterEqual(len(poses),1000/(1.10 if loaded else 1.25))
            self.assertLessEqual(t.max_arc,.003 if loaded else .006)
            self.assertGreater(t.max_arc,0)
            np.testing.assert_allclose(poses[:,4],t.pose[4])

    def test_baseline(self):
        self.assertEqual(verify_base(),hashlib.sha256(BASE.read_bytes()).hexdigest())
        for name,value in json.loads((RUN/'baselines/sha256.json').read_text()).items():
            if name.endswith('.zip'):
                # Git contains the frozen snapshot. The original worker directory is local.
                archived=RUN/'baselines'/name
                self.assertEqual(hashlib.sha256(archived.read_bytes()).hexdigest(),value)
                source=RUN.parent/name
                if source.exists():
                    self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),value)

    def test_transfer(self):
        env=MotionEnv()
        try:
            agent=warm_start(env)
            np.testing.assert_array_equal(agent.predict(np.ones(43,dtype=np.float32),deterministic=True)[0],np.zeros(3))
            np.testing.assert_array_equal(agent.policy.mlp_extractor.policy_net[0].weight.detach().numpy()[:,:33],
                                          frozen().policy.mlp_extractor.policy_net[0].weight.detach().numpy())
        finally:
            env.close()

    def test_guard(self):
        r=dict(seed=1,outcome='pass',peak_mN=50,seconds=50,collision=False,
               alignment_mm=1,worst_mm=1.2,stop=False,motion=10,retries=0)
        self.assertGreater(motion_score([r],[dict(r,seconds=45)]),motion_score([r],[r]))
        for change in [dict(peak_mN=51),dict(collision=True),dict(outcome='alignment'),dict(alignment_mm=1.5)]:
            self.assertIsNone(motion_score([r],[dict(r,seconds=45,**change)]))
