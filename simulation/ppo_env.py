"""Gymnasium bridge for the existing three-layer MuJoCo task."""
import math
import numpy as np
import gymnasium as gym
from greenlet import greenlet, getcurrent
import mujoco as mj
from policy import Trial, load_weights
from sensors import HEIGHT, WIDTH, TARGET, model, sonar

# At most 1.5 mm radial/tangential, 3 degrees roll, 0.08 mm per finger.
SCALE = np.array([.0015,.0015,.05236,.00008])
INTERVAL = 25


class Residual:
    """Shared bounded, interpolated corrections for training and Studio playback."""
    def __init__(self, decide):
        self.decide = decide
        self.active = False
        self.value = np.zeros(4)
        self.target = self.value.copy()

    def phase(self,layer,index,xy,angle,goal,z):
        self.layer,self.index = layer,index
        self.xy,self.angle,self.goal,self.z = xy,angle,goal,z
        self.active = index >= 1
        if not self.active:
            self.value[:] = 0
            self.target[:] = 0

    def observation(self,t,progress):
        echo = t.range_reading() if hasattr(t,"range_reading") else sonar(t.m,t.d,t.rng)
        obs = np.r_[self.layer-1,np.eye(10)[self.index-1],progress,
                    self.xy/.19, math.sin(4*self.angle), math.cos(4*self.angle),
                    (self.goal-[TARGET,0])/.005, (self.z-self.layer*.04)/.003,
                    t.d.qpos[:5]/3, (t.d.qpos[5:7]-.02)/.01,
                    np.zeros(2) if getattr(t,"blind",False) else t.d.actuator_force[5:7], echo/.5 if np.isfinite(echo) else -1,
                    self.value]
        return np.clip(obs,-1,1).astype(np.float32)

    def adjust(self,t,cmd,step,n):
        if (step-1)%INTERVAL == 0:
            action = self.decide(t,self,self.observation(t,step/n))
            self.target = np.clip(np.asarray(action,dtype=float),-1,1)
            self.increment = (self.target-self.value)*(.18/INTERVAL)
        self.value += self.increment
        # Fade corrections in on approach, then out once the fingers open.
        fade = step/n if self.index==1 else 1-step/n if self.index==10 else 1.
        dr,dy,roll,gap = self.value*SCALE*fade
        cmd[0] += dy/cmd[1]
        cmd[1] += dr
        cmd[3] += roll
        cmd[4] += gap
        return cmd


class StackEnv(gym.Env):
    """One episode includes scan, three pickups, support checks and a five-second hold."""
    def __init__(self):
        self.action_space = gym.spaces.Box(-1.,1.,(4,),dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1.,1.,(33,),dtype=np.float32)
        self.m = model()
        self.eye = mj.Renderer(self.m,HEIGHT,WIDTH)
        self.weights = load_weights()
        self.task = None

    def _decision(self,t,c,obs):
        # Only rewards use simulated cube poses. Observations are sensor/controller data.
        i,j = c.layer,c.index
        cube = t.d.xpos[-3+getattr(t,'active_cube',i)]
        goal = np.r_[c.goal,c.z+.020] if hasattr(t,'order') else t.targets[i]
        error = np.linalg.norm(cube-goal)*1000
        reward = -.002*float(self.last@self.last)
        if j in (2,3):
            pads = [t.d.geom_xpos[g] for g in self.pad_ids]
            miss = np.linalg.norm((pads[0][:2]+pads[1][:2])*.5-cube[:2])*1000
            reward += .03*math.exp(-miss/2)
        if 4<=j<=7:
            reward += .025 if cube[2]>.035 else -.025
        if j>=8:
            reward += .06*math.exp(-error/2) - min(.25,max(0,t.peak[i]-.045)*4)
        if j==10 and self.previous!=10:
            reward += 3 if error<3 else -2
        self.previous = j
        if t.collision:
            reward -= .05
        self.last = getcurrent().parent.switch((obs,reward))
        return self.last

    def _episode(self):
        return self.trial.run(self.weights)

    def make_trial(self,options):
        return Trial(self.m,self.eye,self.layout)

    def install_controller(self,t):
        t.residual=Residual(self._decision)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.previous = -1
        self.last = np.zeros(4)
        self.layout = int((options or {}).get('layout',self.np_random.integers(1000000,2000000)))
        t = self.trial = self.make_trial(options or {})
        t.gentle = t.reference = True
        if not t.mount_error and not hasattr(t,'spec'):
            t.mount_error = self.np_random.uniform(-.003,.003)
        self.pad_ids = [int(self.m.body_geomadr[self.m.joint(name).bodyid[0]]) for name in ('left','right')]
        self.install_controller(t)
        self.task = greenlet(self._episode)
        result = self.task.switch()
        self.early = result if self.task.dead else None
        self.obs = np.zeros(self.observation_space.shape,np.float32) if self.early else result[0]
        return self.obs,{'layout':self.layout}

    def step(self,action):
        if self.task is None:
            raise RuntimeError('Reset the environment before stepping')
        result = self.early or self.task.switch(np.asarray(action).copy())
        if self.task.dead:
            success = result=='pass'
            info = dict(is_success=success,outcome=result,layout=self.layout,case=getattr(self.trial,'case','normal'),
                        peak_mN=float(self.trial.peak.max()*1000))
            self.task = None
            return self.obs, (10. if success else -10.), True,False,info
        self.obs,reward = result
        return self.obs,float(reward),False,False,{}

    def close(self):
        self.task = None
        self.eye.close()


class EdgeEnv(StackEnv):
    combined = False
    def __init__(self):
        super().__init__()
        from edge import frozen_weights
        self.weights = frozen_weights()
        self.deck = []

    def make_trial(self,options):
        from edge import EdgeTrial
        from scenarios import CASES,PROBS,COMBOS
        if 'case' in options:
            case = options['case']
        else:
            if not self.deck:
                cases = COMBOS if self.combined else np.repeat(CASES,np.rint(np.array(PROBS)*20).astype(int))
                self.deck = list(self.np_random.permutation(cases))
            case = str(self.deck.pop())
        return EdgeTrial(self.m,self.eye,self.layout,case)


class ComboEnv(EdgeEnv):
    combined = True
