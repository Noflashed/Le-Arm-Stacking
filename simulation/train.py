"""Train a small residual pose network with labels available only during training."""
import argparse
import json
import math
import torch
from torch import nn
import numpy as np
import mujoco as mj
from sensors import (model, reset, observe, scan_pose, ik, HEIGHT, WIDTH, VIEWS, WEIGHTS)


def examples(m, renderer, seed):
    rng = np.random.default_rng(seed+98000)
    d = reset(m,seed)
    for yaw,radius in VIEWS:
        d.qpos[:7] = ik(scan_pose(yaw,radius))
        mj.mj_forward(m,d)
        _, _, items = observe(m,d,renderer,rng)
        for i, (_,xy,a,features,_,_) in items.items():
            body = d.body(f'cube{i}')
            truth = math.atan2(body.xmat[3],body.xmat[0])
            da = (truth-a+math.pi/4) % (math.pi/2) - math.pi/4
            yield features, [*((body.xpos[:2]-xy)*1000), da/.02]


def train(count):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    m = model()
    with mj.Renderer(m,HEIGHT,WIDTH) as renderer:
        rows = []
        for seed in range(count+40):
            if seed == count:
                split = len(rows)
            rows.extend(examples(m,renderer,seed))
            if seed % 25 == 0:
                print(f'Captured {seed+1}/{count+40} layouts',flush=True)
    x,y = [torch.tensor(np.asarray(a),dtype=torch.float32) for a in zip(*rows)]
    net = nn.Sequential(nn.Linear(6,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2))
    opt = torch.optim.Adam(net.parameters(), lr=.006)
    for epoch in range(160):
        for ids in torch.randperm(split).split(128):
            loss = nn.functional.smooth_l1_loss(net(x[ids]), y[ids,:2])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        before = y[split:]
        after = before.clone()
        after[:,:2] -= net(x[split:])
        metrics = dict(train_layouts=count, validation_layouts=40, train_samples=split,
                       validation_samples=len(after), epochs=160)
        for name,e in [('raw',before),('trained',after)]:
            metrics[name+'_mean_xy_mm'] = torch.linalg.norm(e[:,:2],dim=1).mean().item()
            metrics[name+'_mean_angle_deg'] = e[:,2].abs().mean().item()*.02*180/math.pi
        print(metrics)
        np.savez(WEIGHTS, **{f'{kind[0]}{i}':getattr(layer,kind).numpy()
                for i,layer in enumerate(net[::2]) for kind in ('weight','bias')})
        WEIGHTS.with_suffix('.json').write_text(json.dumps(metrics,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layouts',type=int,default=400,choices=range(1,9900),metavar='N')
    train(parser.parse_args().layouts)
