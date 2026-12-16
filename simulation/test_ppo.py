import unittest
import numpy as np
from ppo_env import StackEnv


class TrainingTest(unittest.TestCase):
    def test_episode(self):
        env = StackEnv()
        try:
            obs,meta = env.reset(seed=73)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertGreaterEqual(meta['layout'],1000000)
            for i in range(1600):
                obs,reward,done,truncated,info = env.step(np.zeros(4,dtype=np.float32))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(reward))
                self.assertFalse(truncated)
                if done:
                    break
            self.assertTrue(done)
            self.assertEqual(info['outcome'],'pass')
            self.assertEqual(len(env.trial.touch_height),3)
            self.assertGreater(i,800)
        finally:
            env.close()


if __name__=='__main__':
    unittest.main()
