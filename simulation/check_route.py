from route import *
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from robust import write_suite
from ppo_play import attach
from robust_env import metrics
from sensors import model,HEIGHT,WIDTH
import mujoco as mj

def main():
    print(verify_base())
    e=RouteEnv()
    try:
        check_env(e,warn=True)
        print('Gym OK')
        agent=PPO.load(BASE,env=e,device='cpu')
        import torch
        torch.set_num_threads(1)
        assert agent.num_timesteps==400000
        cases={s['seed']:s for s in write_suite()}
        for seed in (7000002,7000000,7000957,7000901,7000170):
            o,_=e.reset(options={'spec':cases[seed]})
            while True:
                o,r,d,_,info=e.step(agent.predict(o,deterministic=True)[0])
                if d:break
            t=e.trial
            print(seed,info['outcome'],round(t.d.time,2),t.reroutes,t.shortcuts,t.fused,t.heights,t.events)
    finally:
        e.close()

if __name__=='__main__':
    main()
