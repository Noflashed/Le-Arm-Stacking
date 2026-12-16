"""Paired edge benchmark. Both checkpoints use identical scans and recovery logic."""
import argparse
import csv
import numpy as np
import mujoco as mj
from sensors import HEIGHT,WIDTH,model
from edge import BASELINE,EDGE,COMBO,EdgeTrial,frozen_weights
from scenarios import CASES,COMBOS
from ppo_play import attach,load_agent


def benchmark(seed,rounds,checkpoint=None,combo=False):
    cases = COMBOS if combo else CASES
    source = EDGE if combo else BASELINE
    target = COMBO if combo else EDGE
    checkpoint = checkpoint or target/'latest.zip'
    prior,current = ('edge','combo') if combo else ('original','edge')
    agents = {prior:load_agent(source/'step_100000.zip'),current:load_agent(checkpoint)}
    step=agents[current].num_timesteps
    weights=frozen_weights()
    m=model()
    wins={name:0 for name in agents}
    stops={name:0 for name in agents}
    dest=target/f'benchmark_{step}_{seed}.csv'
    with mj.Renderer(m,HEIGHT,WIDTH) as eye, dest.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','scenario','controller','outcome','stable_stop','order','retries',
                         'alignment_mm','absolute_mm','peak_mN','events'])
        for j in range(rounds):
            for case in cases:
                for name,agent in agents.items():
                    t=EdgeTrial(m,eye,seed+j,case)
                    attach(t,agent)
                    result=t.run(weights)
                    stop='unstable' in case and result in ('unstable tower','unstable or unknown layers')
                    stops[name]+=int(stop)
                    wins[name]+=int(result=='pass')
                    writer.writerow([seed+j,case,name,result,stop,t.order,t.retries,
                                     round(t.relative*1000,3) if t.absolute_mm is not None else '',
                                     t.absolute_mm,t.peak.max()*1000,' | '.join(t.events)])
                    f.flush()
                    print(seed+j,case,name,result,flush=True)
    print(f"Stacks out of {rounds*(len(cases)-1)}   {prior} {wins[prior]}   {current} {wins[current]}    "
          f"Stops out of {rounds}   {prior} {stops[prior]}   {current} {stops[current]}")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=84000)
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--checkpoint')
    p.add_argument('--combo',action='store_true')
    args=p.parse_args()
    benchmark(args.seed,args.rounds,args.checkpoint,args.combo)
