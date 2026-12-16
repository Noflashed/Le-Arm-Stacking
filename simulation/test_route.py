import unittest
import numpy as np
from route import BASE,ORIGINAL,RouteTrial,RouteEnv,verify_base
from motion import MotionTrial
from ppo_play import load_agent
from unittest.mock import patch


class RouteTests(unittest.TestCase):
    def test_policy_pair(self):
        verify_base()
        parent=load_agent(BASE)
        self.assertEqual(parent.num_timesteps,400000)
        self.assertEqual(parent.action_space.shape,(3,))
        self.assertEqual(load_agent(ORIGINAL).action_space.shape,(4,))
        self.assertIs(RouteEnv.trial_type,RouteTrial)

    def test_pickup(self):
        t=object.__new__(RouteTrial)
        t.missed=None
        t.order=[]
        t.reroutes=0
        t.pose=np.array([1.,.12,.105,0,.026])
        t.rebuilding=False
        t.retries=0
        t.objects={0:(np.array([.08,-.12]),0),1:(np.array([.08,.12]),0)}
        options=[(.03,0,.2),(.029,1,.3)]
        t.navigator=lambda obs:np.zeros(3)
        self.assertEqual(t.choose_plan(options),options[1])
        t.navigator=lambda obs:np.array([1,-1,0])
        self.assertEqual(t.choose_plan(options),options[0])
        t.missed=(0,.2)
        t.events=[]
        self.assertEqual(t.choose_plan(options),options[1])

    def test_guarded_heights(self):
        t=object.__new__(RouteTrial)
        t.heights=[]
        t.edge_size=.042
        t.support_z=.042
        t.pose=np.array([0,.12,.105,0,.026])
        for extreme in (-1,1):
            t.request=lambda *args:np.full(3,extreme)
            for r in (.12,.15,.18):
                xy=np.array([r,0])
                original=MotionTrial.pickup_path(t,xy,0.,1,0.)
                path=t.pickup_path(xy,0.,1,0.)
                self.assertLessEqual(path[1][1][2],original[1][1][2])
                self.assertEqual(path[1][1][2],path[4][1][2])
                self.assertEqual(path[2:4],original[2:4])
                self.assertGreaterEqual(t.withdrawal(1,False)[1],.119)
                self.assertEqual(t.withdrawal(2,False),(.92,.138))

    def test_stationary_fallback(self):
        t=object.__new__(RouteTrial)
        t.retries=1
        with patch.object(MotionTrial,'check_view') as full:
            t.check_view(1,.11)
            full.assert_called_once_with(1,.11,False)

    def test_fusion(self):
        t=object.__new__(RouteTrial)
        t.retries=t.shortcuts=t.fused=t.local_checks=0
        t.pose=np.array([0,.12,.105,0,.026])
        t.d=type('Clock',(),{'time':1.})()
        t.expected={2}
        t.found,t.memory,t.last_view,t.hints={},{},{},{}
        item=(5.,np.array([.15,.06]),.1)
        t.sightings={2:(.8,item)}
        t.read=lambda:{2:item}
        t.check_view(0,.12)
        self.assertEqual(t.fused,1)
        self.assertIn(2,t.found)
