"""V7. PPO selects timing and path shape only in elevated, non-contact transit."""
import hashlib
import json
from functools import lru_cache
import numpy as np
from gymnasium.spaces import Box
from greenlet import getcurrent
from rebuild import RebuildTrial,RebuildEnv,ROOT,weights
from ppo_env import Residual
from ppo_play import load_agent
from sensors import OPEN

RUN=ROOT/'v7'
TRAIN=RUN/'training'
FAILURES=RUN/'failures'
BASE=RUN/'baselines/v6/best.zip'
OBS=43


def verify_base():
    digest=hashlib.sha256(BASE.read_bytes()).hexdigest()
    if digest!=json.loads(BASE.with_suffix('.json').read_text())['model']:
        raise ValueError('V6 winner checksum mismatch')
    return digest


@lru_cache(maxsize=1)
def frozen():
    verify_base()
    return load_agent(BASE)


def install(t,decide):
    grip=frozen()
    t.residual=Residual(lambda t,c,obs:grip.predict(obs,deterministic=True)[0])
    t.navigator=decide


def smooth(p):
    return p*p*(3-2*p)


class MotionTrial(RebuildTrial):
    navigator=None

    def __init__(self,*args):
        super().__init__(*args)
        self.transit=0.
        self.saved_seconds=0.
        self.changes=0.
        self.plans=0
        self.max_arc=0.
        self.rate=1.

    def motion_path(self,n,delta,scoring):
        if (self.navigator is None or scoring or self.descending or self.probe is not None
                or self.collision or len(delta)!=5 or n*self.m.opt.timestep<.24):
            return None
        end=self.pose+delta
        if (min(self.pose[2],end[2])<.085 or min(self.pose[1],end[1])<.065
                or abs(delta[4])>1e-7 or abs(delta[0])+10*abs(delta[1])<.08):
            return None
        c=self.residual
        phase=c.index if c is not None and c.active else 0
        loaded=self.pose[4]<OPEN-.001
        if phase not in (0,1,5,6) or (loaded and phase not in (5,6)):
            return None
        # Keep the original trajectory near contact, during raking and above a finished stack.
        if len(self.order)>=3 or self.phase.startswith('Pull back'):
            return None
        return self.transit_path(n,delta,phase,loaded)

    def observe_motion(self,phase,delta,p,action,loaded):
        c=self.residual
        active=bool(phase)
        obs=np.zeros(OBS,dtype=np.float32)
        obs[0]=len(self.order)-1
        if active:
            obs[phase]=1
            obs[12:14]=c.xy/.19
            obs[14:16]=[np.sin(4*c.angle),np.cos(4*c.angle)]
            obs[16:18]=(c.goal-[.129,0])/.005
            obs[18]=(c.z-c.layer*.04)/.003
            obs[29:33]=c.value
        obs[11]=p
        obs[19:24]=self.d.qpos[:5]/3
        obs[24:26]=(self.d.qpos[5:7]-.02)/.01
        if not self.blind:
            obs[26:28]=self.d.actuator_force[5:7]
        obs[28]=-1
        obs[33:]=[delta[0]/3,delta[1]/.12,delta[2]/.1,self.pose[1]/.2,
                  self.pose[2]/.15,float(loaded),float(self.rebuilding),*action]
        return np.clip(obs,-1,1)

    def transit_path(self,n,delta,phase,loaded):
        # Smooth policy outputs over ~100 ms. The arch and yaw timing taper
        # to zero at both endpoints, leaving the original fine trims intact.
        dt=self.m.opt.timestep
        step=0
        ticks=0.
        target=np.zeros(3)
        state=target.copy()
        self.plans+=1
        yaw_fraction=0.
        while ticks<n:
            if step%25==0:
                obs=self.observe_motion(phase,delta,ticks/n,state,loaded)
                target=np.clip(np.asarray(self.navigator(obs),dtype=float),-1,1)
                if target.shape!=(3,) or not np.isfinite(target).all():
                    raise ValueError('Invalid transit command')
            step+=1
            diff=(target-state)*min(1.,dt/.1)
            state+=diff
            self.changes+=abs(diff[0])+abs(diff[1])+abs(diff[2])
            self.rate=1+state[0]*(.10 if loaded else .25)
            ticks=min(n,ticks+self.rate)
            p=ticks/n
            bend=16*p*p*(1-p)*(1-p)
            cmd=self.pose+delta*smooth(p)
            # Inward arc shortens the path during base rotation. Keep a
            # conservative radius and the original vertical clearance.
            arc=max(0.,state[1])*bend*min(.003 if loaded else .006,max(0.,cmd[1]-.075))
            cmd[1]-=arc
            # No reversal or jump in yaw when the requested timing changes.
            shift=bend*state[2]*(.015 if loaded else .03)
            limit=(1.8 if loaded else 2.3)/n
            yaw_fraction=max(yaw_fraction,1-(n-ticks)*limit/(1.10 if loaded else 1.25),
                             min(yaw_fraction+limit,smooth(p)+shift))
            cmd[0]=self.pose[0]+delta[0]*yaw_fraction
            self.max_arc=max(self.max_arc,arc)
            self.transit+=dt
            self.saved_seconds+=(self.rate-1)*dt
            yield step,p,cmd
        self.rate=1.


class MotionEnv(RebuildEnv):
    trial_type=MotionTrial
    failures=FAILURES
    train_dir=TRAIN

    def __init__(self,record=False):
        super().__init__(record=record)
        self.action_space=Box(-1.,1.,(3,),dtype=np.float32)
        self.observation_space=Box(-1.,1.,(OBS,),dtype=np.float32)

    def install_controller(self,t):
        self.previous_bonus=0.
        install(t,lambda obs:getcurrent().parent.switch((obs,0.)))

    def step(self,action):
        obs,r,done,trunc,info=super().step(action)
        t=self.trial
        # Reward time saved vs this segment's nominal duration, bounded so
        # a faster failure cannot outrank a stable tower. Avoid control chatter.
        bonus=float(np.clip(.18*t.saved_seconds-.002*t.changes,-1.,1.))
        if done and not info['is_success']:
            bonus=min(0.,bonus)
        # Above the existing 45 mN reference, remove the speed bonus
        # progressively. StackScore also penalises load independently.
        if bonus>0:
            bonus*=float(np.clip((.100-max(t.peak))/.055,0.,1.))
        r+=bonus-self.previous_bonus
        self.previous_bonus=bonus
        if done:
            info.update(transit=t.transit,saved_seconds=t.saved_seconds,arc_mm=t.max_arc*1000)
        return obs,float(r),done,trunc,info


def warm_start(env):
    import torch
    from stable_baselines3 import PPO
    parent=frozen()
    agent=PPO('MlpPolicy',env,n_steps=1000,batch_size=100,n_epochs=5,
              learning_rate=.00025,gamma=.995,gae_lambda=.95,seed=72041,
              policy_kwargs=dict(log_std_init=-.75),device='cpu',
              tensorboard_log=str(TRAIN/'tensorboard'))
    # Preserve learned features and value estimates. The new action units
    # have no direct mapping to the old grip and placement corrections.
    src=parent.policy.state_dict()
    with torch.no_grad():
        for key,param in agent.policy.named_parameters():
            if key.startswith('action_net'):
                param.zero_()
            elif key!='log_std':
                if param.shape==src[key].shape:
                    param.copy_(src[key])
                else:
                    assert key.endswith('.0.weight') and src[key].shape[1]==33
                    param.zero_()
                    param[:,:33].copy_(src[key])
    return agent


def failure_trial(m,eye,name):
    row=json.loads((FAILURES/(name+'.json')).read_text())
    actions=iter(np.load(FAILURES/(name+'.npy'),allow_pickle=False))
    t=MotionTrial(m,eye,row['spec'])
    install(t,lambda obs:next(actions))
    return t
