"""Deterministic PPO playback and paired evaluation on the same physical trials."""
import argparse
import csv
import numpy as np
import mujoco as mj
from ppo_env import Residual
from policy import Trial,load_weights
from sensors import ROOT,WIDTH,HEIGHT,model

RUN = ROOT/'ppo_run'


def load_agent(path=None):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    return PPO.load(path or RUN/'latest.zip',device='cpu')


def attach(trial,agent):
    if agent.action_space.shape==(3,):
        from motion import install
        install(trial,lambda obs:agent.predict(obs,deterministic=True)[0])
        return
    trial.residual = Residual(lambda t,c,obs:agent.predict(obs,deterministic=True)[0])


def compare(seed,count,path=None):
    agent = load_agent(path)
    m = model()
    weights = load_weights()
    dest = RUN/f'compare_{agent.num_timesteps}_{seed}.csv'
    with mj.Renderer(m,HEIGHT,WIDTH) as eye, dest.open('w',newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['seed','controller','outcome','worst_mm','peak_mN','mount_mm'])
        wins = [0,0]
        for s in range(seed,seed+count):
            for k,name in enumerate(('baseline','ppo')):
                t = Trial(m,eye,s)
                t.gentle = t.reference = True
                t.mount_error = np.random.default_rng(s).uniform(-.003,.003)
                if k:
                    attach(t,agent)
                result = t.run(weights)
                wins[k] += int(result=='pass')
                writer.writerow([s,name,result,t.worst.max()*1000 if t.worst.any() else '',
                                 t.peak.max()*1000,t.mount_error*1000])
                log.flush()
            print(f'{s-seed+1}/{count}   Baseline {wins[0]} passed    PPO {wins[1]} passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=750000)
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--checkpoint',type=str)
    a=p.parse_args()
    compare(a.seed,a.count,a.checkpoint)
