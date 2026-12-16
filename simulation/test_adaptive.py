import unittest
import numpy as np
from adaptive import AdaptiveTrial


class SearchTests(unittest.TestCase):
    def trial(self):
        t=object.__new__(AdaptiveTrial)
        t.order=[0,1]
        t.d=type('Time',(),{'time':1.})()
        t.pose=np.zeros(5)
        t.events=[]
        t.memory={}
        t.hints={}
        t.last_view={}
        t.rebuilding=False
        t.scan_seconds=0.
        t.missed=None
        return t

    def test_stop_at_confirmation(self):
        t=self.trial()
        seen=[]
        def visit(y,r,local):
            seen.append(local)
            t.found[2]=(1,np.array([.07,.14]),0,[],None,False)
        t.check_view=visit
        t.locate(None)
        self.assertEqual(seen,[False])

    def test_stale_memory_requires_confirmation(self):
        t=self.trial()
        t.memory[2]=np.array([.12,.08])
        t.last_view[2]=(.6,.11)
        visits=[]
        t.check_view=lambda *args:visits.append(args)
        self.assertEqual(t.locate(None),{})
        self.assertEqual(visits[0],(.6,.11,True))
        self.assertIn('Expand search',t.events)
        self.assertEqual(len(visits),len(set((round(y,3),round(r,3)) for y,r,_ in visits)))

    def test_moving_hint_retargets_local_check(self):
        t=self.trial()
        t.hints[2]=(.9,np.array([.09,-.1]))
        t.memory[2]=np.array([.14,.07])
        visits=[]
        t.check_view=lambda *args:visits.append(args)
        t.locate(None)
        self.assertLess(visits[0][0],0)
        self.assertTrue(visits[0][2])
