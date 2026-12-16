"""Paired contact and alignment experiment. Test perturbations never enter sensor estimates."""
import argparse
import csv
import numpy as np
import mujoco as mj
from sensors import HEIGHT, WIDTH, model, ROOT
from policy import Trial,load_weights


def shift(t,layer,delta):
    # Reposition the settled substack between placements only, then let it settle.
    for j in range(layer):
        t.d.qpos[7+7*j:9+7*j] += delta
    mj.mj_forward(t.m,t.d)
    t.move(.15,t.pose)


def benchmark(n,adaptive,perturbed):
    m = model()
    weights = load_weights()
    tag = ('gentle' if adaptive else 'fixed')+('_shift' if perturbed else '_still')
    with mj.Renderer(m,HEIGHT,WIDTH) as eye, (ROOT/(tag+'.csv')).open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['seed','outcome','peak_mN','alignment_mm','support_motion_mm','worst_mm'])
        for seed in range(40000,40000+n):
            t = Trial(m,eye,seed)
            t.gentle = adaptive
            t.reference = True
            rng = np.random.default_rng(seed)
            a = rng.uniform(-np.pi,np.pi)
            direction = np.array([np.cos(a),np.sin(a)])
            def perturb(t,layer):
                if perturbed:
                    shift(t,layer,direction*(.0018 if layer==1 else -.0008))
                t.before = t.d.xpos[-3:-3+layer,:2].copy()
            t.perturb = perturb
            result = t.run(weights)
            rows = [seed,result,round(1000*t.peak.max(),3),
                    round(1000*max(t.alignment,default=0),4),
                    round(1000*max(t.motion,default=0),4),round(1000*t.worst.max(),4)]
            out.writerow(rows)
            f.flush()
            print(*rows,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=20)
    parser.add_argument('--fixed',action='store_true')
    parser.add_argument('--shift',action='store_true')
    args = parser.parse_args()
    benchmark(args.count,not args.fixed,args.shift)
