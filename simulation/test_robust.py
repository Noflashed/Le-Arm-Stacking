import hashlib
import json
import unittest
from collections import Counter
from reliability import validation,rank,summary
from robust import RUN,ROOT,CATEGORIES,suite,specification
from robust_env import Curriculum
import numpy as np
from tempfile import TemporaryDirectory
from pathlib import Path


class ReliabilityTests(unittest.TestCase):
    def test_suite(self):
        cases=[json.loads(line) for line in (RUN/'benchmark.jsonl').read_text().splitlines()]
        self.assertEqual(cases,suite())
        self.assertEqual(Counter(s['category'] for s in cases),CATEGORIES)
        seeds=[s['seed'] for s in cases+validation()]
        self.assertEqual(len(set(seeds)),1036)
        self.assertGreaterEqual(min(seeds),6000000)

    def test_baselines(self):
        folder=RUN/'baselines'
        for name,digest in json.loads((folder/'sha256.json').read_text()).items():
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),digest)

    def test_curriculum(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            saved=specification(3000021,'combined')
            (folder/'failure.json').write_text(json.dumps(dict(spec=saved)))
            c=Curriculum(np.random.default_rng(123),folder)
            batch=[c.draw() for i in range(20)]
            self.assertEqual(Counter(r[0] for r in batch),dict(random=6,replay=5,variant=4,combined=3,easy=2))
            for mode,spec,parent in batch:
                if mode=='replay':
                    self.assertEqual(spec,saved)
                if mode=='variant':
                    self.assertEqual(spec['seed'],saved['seed'])
                    self.assertNotEqual(spec,saved)
            self.assertGreater(sum(c.draw(True)[2] is not None for i in range(100)),70)

    def test_selection(self):
        row=dict(outcome='pass',collision=False,stop=False,alignment_mm=1,worst_mm=2,
                 peak_mN=23,seconds=14,retries=0,motion=1)
        good=summary([row,dict(row,outcome='unstable tower',stop=True)])
        self.assertEqual((good['passed'],good['stops'],good['failed']),(1,1,0))
        self.assertGreater(rank(good),rank(summary([row,dict(row,collision=True)])))

    def test_unreachable_is_failure(self):
        from unittest.mock import patch
        from sensors import ik,UnreachablePose
        from robust import RobustTrial,EdgeTrial
        with self.assertRaises(UnreachablePose):
            ik([0,.13602,.13687,0,.02])
        trial=object.__new__(RobustTrial)
        trial.events=[]
        with patch.object(EdgeTrial,'run',side_effect=UnreachablePose('limit')):
            self.assertEqual(trial.run({}),'outside workspace')
            self.assertEqual(trial.events,['limit'])

    def test_force_mask(self):
        from types import SimpleNamespace
        from ppo_env import Residual,TARGET
        t=SimpleNamespace(d=SimpleNamespace(qpos=np.zeros(7),actuator_force=np.full(7,.4)),
                          range_reading=lambda:.12,blind=True)
        r=Residual(None)
        r.phase(1,1,np.zeros(2),0,np.array([TARGET,0]),.04)
        np.testing.assert_array_equal(r.observation(t,.5)[-7:-5],[0,0])
        t.blind=False
        np.testing.assert_allclose(r.observation(t,.5)[-7:-5],[.4,.4])
