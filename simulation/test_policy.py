import unittest
import numpy as np
import mujoco as mj
from sensors import WIDTH, HEIGHT, model, reset
from policy import Trial, load_weights


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()
        cls.weights = load_weights()

    def test_no_images_no_pick(self):
        class Blind:
            def update_scene(self,*args,**kwargs):
                pass
            def render(self):
                return np.zeros((HEIGHT,WIDTH,3),np.uint8)
        trial = Trial(self.m,Blind(),1234)
        self.assertEqual(trial.run(self.weights),'missed red,green,blue')
        self.assertFalse(trial.found)

    def test_layout(self):
        a,b = reset(self.m,33),reset(self.m,33)
        np.testing.assert_array_equal(a.qpos,b.qpos)
        self.assertFalse(np.allclose(a.qpos,reset(self.m,34).qpos))

    def test_stack(self):
        with mj.Renderer(self.m,HEIGHT,WIDTH) as eye:
            t = Trial(self.m,eye,30000)
            self.assertEqual(t.run(self.weights),'pass')
            self.assertEqual(len(t.found),3)
            self.assertEqual(t.echoes,3)

    def test_gentle(self):
        from pressure_test import shift
        def perturb(t,layer):
            shift(t,layer,np.array([0.,.0018 if layer==1 else -.0008]))
            t.before = t.d.xpos[-3:-3+layer,:2].copy()
        with mj.Renderer(self.m,HEIGHT,WIDTH) as eye:
            t = Trial(self.m,eye,40000)
            t.gentle = True
            t.perturb = perturb
            self.assertEqual(t.run(self.weights),'pass')
            self.assertEqual(len(t.touch_height),3)
            self.assertGreater(t.measurements[1][1],.001)
            self.assertLess(max(t.alignment),.001)
            self.assertTrue(np.all((t.peak>.008)&(t.peak<.055)))

    def test_camera_error(self):
        errors = []
        with mj.Renderer(self.m,HEIGHT,WIDTH) as eye:
            for reference in [False, True]:
                t = Trial(self.m,eye,30002)
                t.mount_error = .003
                t.reference = reference
                outcome = t.run(self.weights)
                self.assertIn(outcome, ('position','pass'))
                errors.append(max(t.worst))
                if reference:
                    self.assertEqual(outcome,'pass')
                    self.assertLess(abs(t.mount_error),.0005)
        self.assertLess(errors[1],errors[0]*.6)

    def test_camera_does_not_roll_with_fingers(self):
        d = reset(self.m,51091)
        cam = d.camera('wrist')
        pos,axes = cam.xpos.copy(),cam.xmat.copy()
        d.qpos[4] += .6
        mj.mj_forward(self.m,d)
        np.testing.assert_allclose(cam.xpos,pos,atol=1e-9)
        np.testing.assert_allclose(cam.xmat,axes,atol=1e-9)
        np.testing.assert_allclose(self.m.camera('wrist').pos,
                                   [-.04016982,.00086176,.05119377],atol=1e-7)
        d.qpos[3] += .1
        mj.mj_forward(self.m,d)
        self.assertGreater(np.linalg.norm(cam.xpos-pos),.005)

    def test_randomisation(self):
        lengths = []
        for seed in range(64):
            d = reset(self.m,seed)
            xy = d.xpos[-3:,:2]
            lengths.extend(np.linalg.norm(xy,axis=1))
            self.assertGreater(np.linalg.norm(xy-np.roll(xy,1,axis=0),axis=1).min(),.068)
        self.assertLess(min(lengths),.123)
        self.assertGreater(max(lengths),.181)


if __name__ == '__main__':
    unittest.main()
