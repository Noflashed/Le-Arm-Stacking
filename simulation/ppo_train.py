"""Train or resume PPO on CPU. One optimizer rollout is exactly 1,000 decisions."""
import argparse
import csv
import json
import os
from pathlib import Path
import time
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from ppo_env import StackEnv,EdgeEnv,ComboEnv

RUN = Path(__file__).resolve().parent/'ppo_run'


def publish(tmp,path):
    # Windows can briefly deny replace while Studio reads a checkpoint or status.
    for attempt in range(100):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if attempt==99:
                raise
            time.sleep(.025)


def write_status(**fields):
    tmp = RUN/'status.tmp'
    tmp.write_text(json.dumps(dict(pid=os.getpid(),time=time.time(),**fields)))
    publish(tmp,RUN/'status.json')


class Tracking(BaseCallback):
    def __init__(self,total):
        super().__init__()
        self.total = total
        self.save_step = -1
        self.episodes = 0
        self.wins = 0
        self.rewards = []
        self.pause = False

    def status(self,state):
        write_status(state=state,step=self.num_timesteps,total=self.total,
                     saved=max(0,self.save_step),episodes=self.episodes,wins=self.wins,
                     mean_reward=sum(self.rewards[-10:])/max(1,len(self.rewards[-10:])))

    def save(self):
        tmp = RUN/'saving.zip'
        self.model.save(tmp)
        publish(tmp,RUN/'latest.zip')
        self.save_step = self.num_timesteps
        if self.save_step%25000==0:
            import shutil
            archive=RUN/f'step_{self.save_step}.zip'
            if not archive.exists():
                shutil.copyfile(RUN/'latest.zip',tmp)
                publish(tmp,archive)
        print(f'{self.num_timesteps}/{self.total}   {self.wins}/{self.episodes} episodes passed',flush=True)

    def _on_rollout_start(self):
        self.num_timesteps = self.model.num_timesteps
        if self.num_timesteps and (self.num_timesteps%5000==0 or (RUN/'pause').exists()):
            self.save()
        self.status('training')

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.episodes += 1
                self.wins += int(info['is_success'])
                self.rewards.append(info['episode']['r'])
                with (RUN/'episodes.csv').open('a',newline='') as out:
                    csv.writer(out).writerow([self.num_timesteps,info['layout'],info['outcome'],
                                              self.rewards[-1],info['peak_mN'],info['case']])
        if self.num_timesteps%250==0:
            self.status('training')
        if (RUN/'pause').exists() and self.save_step==self.num_timesteps-1:
            self.pause = True
            self.num_timesteps = self.save_step
            return False
        return True

    def _on_training_end(self):
        if not self.pause:
            self.save()
        self.status('paused' if self.pause else 'complete')


def main(total,edge=False,combo=False,robust=False,recovery=False,rebuild=False,motion=False,route=False):
    global RUN
    if route:
        from route import TRAIN, BASE, RouteEnv, verify_base
        print('V8 routing from V7 400k',verify_base(),flush=True)
        RUN=TRAIN
        robust=True
    elif motion:
        from motion import TRAIN, MotionEnv, verify_base, warm_start
        print('V7 motion PPO with frozen handling policy',verify_base(),flush=True)
        RUN=TRAIN
        robust=True
    elif rebuild:
        from rebuild import TRAIN, BASE, RebuildEnv, verify_base
        print('V6 adaptive StackScore with time and base rotation costs, SHA256',verify_base(),flush=True)
        RUN=TRAIN
        robust=True
    elif recovery:
        from recovery import TRAIN, BASE, RecoveryEnv, verify_base
        print('V5 StackScore   source SHA256',verify_base(),flush=True)
        RUN=TRAIN
        robust=True
    elif robust:
        from robust_env import TRAIN,RobustEnv
        from robust import BASE
        RUN=TRAIN
    elif edge or combo:
        from edge import EDGE,BASELINE,COMBO
        RUN = COMBO if combo else EDGE
    RUN.mkdir(exist_ok=True)
    lock = RUN/'trainer.lock'
    import msvcrt
    with lock.open('a+b') as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        torch.set_num_threads(1)
        (RUN/'pause').unlink(missing_ok=True)
        path = RUN/'latest.zip'
        env = RouteEnv(record=True) if route else MotionEnv(record=True) if motion else RebuildEnv(record=True) if rebuild else RecoveryEnv(record=True) if recovery else RobustEnv() if robust else ComboEnv() if combo else EdgeEnv() if edge else StackEnv()
        try:
            cb = Tracking(total)
            log = RUN/'episodes.csv'
            if path.exists():
                agent = PPO.load(path,env=env,device='cpu')
                agent.set_random_seed(73+agent.num_timesteps)
                cb.save_step = agent.num_timesteps
                if log.exists():
                    rows = list(csv.reader(log.read_text().splitlines()))[1:]
                    rows = [r for r in rows if int(r[0])<=cb.save_step]
                    cb.episodes = len(rows)
                    cb.wins = sum(r[2]=='pass' for r in rows)
                    cb.rewards = [float(r[3]) for r in rows]
                else:
                    rows = []
            elif route:
                rows=[]
                agent=PPO.load(BASE,env=env,device='cpu',tensorboard_log=str(RUN/'tensorboard'))
                if agent.num_timesteps!=400000:
                    raise ValueError('Expected the V7 400k checkpoint')
                agent.num_timesteps=0
                agent.set_random_seed(81037)
            elif motion:
                rows=[]
                agent=warm_start(env)
            elif robust or edge or combo:
                rows = []
                agent = PPO.load(BASE if robust else (EDGE if combo else BASELINE)/'step_100000.zip',env=env,device='cpu',
                                 tensorboard_log=str(RUN/'tensorboard'))
                agent.num_timesteps = 0
                agent.set_random_seed(62041 if rebuild else 51023 if recovery else 9261 if robust else 3943 if combo else 1729)
            else:
                rows = []
                agent = PPO('MlpPolicy',env,n_steps=1000,batch_size=100,n_epochs=5,
                            learning_rate=.0003,gamma=.995,gae_lambda=.95,seed=73,
                            policy_kwargs=dict(log_std_init=-.75),device='cpu',
                            tensorboard_log=str(RUN/'tensorboard'))
            if robust:
                env.active_steps = agent.num_timesteps
            if agent.num_timesteps>=total:
                print('Target already reached')
                return
            with log.open('w',newline='') as out:
                writer = csv.writer(out)
                writer.writerow(['step','layout','outcome','reward','peak_mN','case'])
                writer.writerows(rows)
            agent.learn(total_timesteps=total-agent.num_timesteps,reset_num_timesteps=False,
                        callback=cb,tb_log_name='LeArm')
        finally:
            env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=100000)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--edge',action='store_true')
    mode.add_argument('--combo',action='store_true')
    mode.add_argument('--robust',action='store_true')
    mode.add_argument('--recovery',action='store_true')
    mode.add_argument('--rebuild',action='store_true')
    mode.add_argument('--motion',action='store_true')
    mode.add_argument('--route',action='store_true')
    args=parser.parse_args()
    steps=args.steps
    if steps<=0 or steps%1000:
        parser.error('Steps must be a positive multiple of 1000')
    main(steps,args.edge,args.combo,args.robust,args.recovery,args.rebuild,args.motion,args.route)
