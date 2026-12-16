"""Three-cube policy using measured wrist views. Simulator truth is reserved for scoring."""
import argparse
import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path

import gentle
import numpy as np
import mujoco as mj
from sensors import (model, reset, observe, predict, scan_pose, ik, HEIGHT, WIDTH,
                     SCAN, VIEWS, WEIGHTS, NAMES, TARGET, OPEN, GRIP_HEIGHT, estimate_mount)


def load_weights(calibrated=True):
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        weights = dict(archive)
    if calibrated:
        weights['drift'] = np.load(WEIGHTS.with_name('release.npy'),allow_pickle=False)
    return weights


def moves(xy, angle, layer, drift=0.):
    yaw = math.atan2(xy[1],xy[0])
    r = np.linalg.norm(xy)
    roll = (yaw-angle+math.pi/4)%(math.pi/2)-math.pi/4
    # Retract at a lower height near full extension before raising the cube.
    approach = min(.090, math.sqrt(.190**2-(r-.010)**2)-.008)
    closed = .0194
    release = GRIP_HEIGHT+.001+layer*.04
    yield 1.1, (yaw,TARGET,.118,0,OPEN)
    yield .65, (yaw,r,approach,roll,OPEN)
    yield .8, (yaw,r,GRIP_HEIGHT,roll,OPEN)
    yield .35, (yaw,r,GRIP_HEIGHT,roll,closed)
    yield .8, (yaw,r,approach,roll,closed)
    yield .65, (yaw,TARGET,.128,0,closed)
    yield 1.25, (0,TARGET,.128,0,closed)
    yield .95, (0,TARGET-drift,release,0,closed)
    yield .35, (0,TARGET-drift,release,0,OPEN)
    yield .85, (0,TARGET,.138,0,OPEN)


class Trial:
    def __init__(self,m,renderer,seed,viewer=None,report=None):
        self.m, self.renderer = m,renderer
        self.d = reset(m,seed)
        self.rng = np.random.default_rng(seed+98000)
        self.pose = scan_pose(SCAN[0])
        self.viewer = viewer
        self.report = report
        self.clock = time.monotonic()
        self.first = m.geom('block0').id
        self.worst = np.zeros(3)
        self.targets = np.array([[TARGET,0,.020+.04*i] for i in range(3)])
        self.collision = False
        self.gentle = False
        self.perturb = None
        self.motion,self.alignment = [],[]
        self.measurements = []
        self.touch_height = []
        self.probe = None
        self.touched = self.descending = False
        self.wrench = np.zeros(6)
        self.peak = np.zeros(3)
        self.echoes = 0
        self.mount_error = 0.
        self.reference = False
        self.residual = None
        self.frame = None
        self.phase = 'Scanning table'
        self.found = {}

    def move(self, seconds, end, scoring=False):
        d, m = self.d,self.m
        n = round(seconds/m.opt.timestep)
        delta = np.array(end)-self.pose
        control = self.residual
        planner=getattr(self,'motion_path',None)
        path=planner(n,delta,scoring) if planner else None
        for sample in (range(1,n+1) if path is None else path):
            if path is None:
                step=sample
                t = step/n
                command = self.pose + delta*(t*t*(3-2*t))
            else:
                step,t,command=sample
            if control is not None and control.active:
                command = control.adjust(self,command,step,n if path is None else step/t)
            d.ctrl[:] = ik(command)
            if hasattr(self,'drive'):
                self.drive()
            mj.mj_step(m,d)
            if d.ncon > 0:
                pairs = d.contact.geom
                if np.any(np.max(pairs,axis=1)<self.first):
                    self.collision = True
                if scoring and np.any((pairs>0)&(pairs<self.first)):
                    self.collision = True
            if self.probe is not None:
                load = gentle.normal_load(self)
                self.peak[self.probe] = max(self.peak[self.probe],load)
                if self.descending and not getattr(self,'blind',False) and load >= gentle.TOUCH_N:
                    self.touched = True
                    self.pose = self.pose + delta*(t*t*(3-2*t))
                    return
            if scoring:
                err = np.linalg.norm(d.xpos[-3:]-self.targets,axis=1)
                self.worst = np.maximum(self.worst,err)
                if hasattr(self,'order'):
                    pts = d.xpos[-3:][self.order]
                    self.relative = max(self.relative,np.linalg.norm(np.diff(pts[:,:2],axis=0),axis=1).max(),
                                        np.abs(pts[:,2]-getattr(self,'edge_size',.04)*np.array([.5,1.5,2.5])).max())
                    # A tumbled cube can rest on any of its six faces.
                    vertical = np.abs(d.xmat[-3:,6:9]).max(axis=1)
                    self.tilt = max(self.tilt,np.arccos(np.clip(vertical,0.,1.)).max())
            if self.frame and step%50 == 0:
                self.frame(self)
            if self.viewer and step%20 == 0:
                if not self.viewer.is_running():
                    raise KeyboardInterrupt
                self.viewer.sync()
                time.sleep(max(0,self.clock+d.time-time.monotonic()))
        self.pose = np.array(end)

    def scan(self, angles, found):
        for yaw,radius in angles:
            self.move(.35,scan_pose(yaw,radius))
            self.move(.08,self.pose)
            rgb,echo,items = observe(self.m,self.d,self.renderer,self.rng,self.mount_error)
            for i,item in items.items():
                if i not in found or item[0] < found[i][0]:
                    found[i] = item
            if self.report:
                self.report(rgb,echo,items,len(found))
        self.echoes = sum(v[-1] for v in found.values())
        return found

    def run(self,weights):
        if self.reference:
            self.phase = 'Checking camera against yellow target'
            self.move(1.2,scan_pose(0))
            self.move(.12,self.pose)
            self.renderer.update_scene(self.d,camera="wrist")
            offset = estimate_mount(self.renderer.render(),self.m,self.d,self.mount_error)
            if offset is None:
                return 'missing reference'
            if abs(offset) > .001:
                self.mount_error -= offset
            self.move(1.2,scan_pose(SCAN[0]))
            self.phase = 'Scanning table'
        found = self.scan(VIEWS,self.found)
        if len(found) < 3:
            found = self.scan([(a,.104) for a in (SCAN[1:]+SCAN[:-1])/2], found)
        if len(found)!=3:
            return 'missed '+','.join(NAMES[i] for i in range(3) if i not in found)
        for layer in range(3):
            self.phase = f"Layer {layer+1}  /  {NAMES[layer].upper()}"
            xy,a = predict(found[layer],weights)
            if not .116 < np.linalg.norm(xy) < .187 or abs(math.atan2(xy[1],xy[0]))>1.57:
                return 'outside workspace'
            if self.report:
                print(NAMES[layer], 'pick mm', np.round(xy*1000,1),flush=True)
            drift = weights['drift'][layer] if weights and 'drift' in weights else 0.
            if layer and self.perturb:
                self.perturb(self,layer)
            path = moves(xy,a,layer,drift)
            if self.gentle:
                failure = gentle.place(self,layer,xy,a,drift,path)
                if failure:
                    return failure
            else:
                for j,(seconds,end) in enumerate(path):
                    if j==7:
                        self.probe = layer
                    self.move(seconds,end)
                self.probe = None
            if layer and self.perturb:
                # Benchmark only. These simulator positions never drive movement.
                centres = self.d.xpos[-3:,:2]
                self.motion.append(np.linalg.norm(centres[:layer]-self.before,axis=1).max())
                self.alignment.append(np.linalg.norm(centres[layer]-centres[layer-1]))
        self.phase = "Checking the stack"
        self.move(.9,(.85,TARGET,.138,0,OPEN))
        self.move(5.,self.pose,scoring=True)
        if self.collision:
            return 'collision'
        return 'pass' if self.worst.max()<.003 else 'position'


def evaluate(seed,count,weights,view=False,output=None,report=None,mount_mm=0.,reference=False,soft=True,grams=3.,softness=8.):
    m = model(grams,softness)
    window = nullcontext()
    if view:
        import mujoco.viewer
        display = reset(m,seed)
        window = mujoco.viewer.launch_passive(m,display)
    passed = 0
    with mj.Renderer(m,HEIGHT,WIDTH) as renderer, window as viewer, (
            open(output,'w',newline='') if output else nullcontext()) as log:
        if viewer:
            viewer.cam.lookat[:]=[.01,0,.16]
            viewer.cam.distance=.70
            viewer.cam.azimuth=130
            viewer.cam.elevation=-22
        if log:
            writer = csv.writer(log)
            writer.writerow(['seed','outcome','echo_matches','worst_mm'])
        for s in range(seed,seed+count):
            trial = Trial(m,renderer,s,viewer,report)
            trial.gentle = soft
            trial.reference = reference
            trial.mount_error = mount_mm/1000
            if viewer:
                mj.mj_copyData(display,m,trial.d)
                trial.d = display
            outcome = trial.run(weights)
            passed += outcome=='pass'
            row = [s,outcome,trial.echoes,round(trial.worst.max()*1000,3) if trial.worst.any() else '']
            print(*row,flush=True)
            if log:
                writer.writerow(row)
                log.flush()
    print(f'{passed}/{count} stacks passed')
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=10000)
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--raw',action='store_true')
    parser.add_argument('--view',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--grams',type=float,default=3.)
    parser.add_argument('--softness',type=float,default=8.,help='Contact time constant in ms')
    parser.add_argument('--fixed',action='store_true',help='Use original fixed-height release for comparison')
    parser.add_argument('--reference',action='store_true',help='Check the wrist offset against the target')
    parser.add_argument('--mount-mm',type=float,default=0.,help='Assumed camera offset error along image up')
    args = parser.parse_args()
    if not 0.1<=args.grams<=50 or not 2<=args.softness<=30:
        parser.error('Use 0.1-50 grams and 2-30 ms softness')
    if args.seed<0 or args.count<1:
        parser.error('Choose a nonnegative seed and positive count.')
    try:
        passed = evaluate(args.seed,args.count,None if args.raw else load_weights(),args.view,args.output,mount_mm=args.mount_mm,reference=args.reference,soft=not args.fixed,grams=args.grams,softness=args.softness)
        raise SystemExit(int(passed!=args.count))
    except KeyboardInterrupt:
        print('Stopped')
