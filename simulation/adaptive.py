"""Short wrist scans. Only observed positions are used for planning."""
import math
import numpy as np
from recovery import RecoveryTrial, RecoveryEnv, BASE, verify_base, weights
from sensors import ROOT, VIEWS, SCAN, detect, predict, scan_pose, OPEN
from robust import write_suite

OUT=ROOT/'adaptive_run'


class MeasuredTrial(RecoveryTrial):
    def __init__(self,*args):
        super().__init__(*args)
        self.scan_count=0
        self.scan_seconds=0.
        self.yaw_distance=0.
        self.last_yaw=self.d.qpos[0]

    def drive(self):
        super().drive()
        self.yaw_distance+=abs(self.d.qpos[0]-self.last_yaw)
        self.last_yaw=self.d.qpos[0]

    def scan(self,angles,found):
        start=self.d.time
        self.scan_count+=len(angles)
        super().scan(angles,found)
        self.scan_seconds+=self.d.time-start


class AdaptiveTrial(MeasuredTrial):
    def __init__(self,*args):
        super().__init__(*args)
        self.memory={}
        self.hints={}
        self.next_image=0.
        self.last_view={}
        self.in_motion=False
        self.motion_frames=0
        self.local_checks=0
        self.camera_rng=np.random.default_rng([self.spec['seed'],self.spec['variation'],610])

    def move(self,seconds,end,scoring=False):
        prior=self.in_motion
        self.in_motion=(not scoring and seconds>=.25 and self.pose[2]>=.09
                        and end[2]>=.09 and end[4]>=OPEN-.001
                        and abs(end[0]-self.pose[0])>.12)
        try:
            return super().move(seconds,end,scoring)
        finally:
            self.in_motion=prior

    def drive(self):
        super().drive()
        # Each nonblocking exposure uses the pose at capture. A moving observation
        # can redirect the next search but never authorise a grasp on its own.
        if not self.in_motion or self.d.time<self.next_image:
            return
        self.next_image=self.d.time+.145
        if self.camera_rng.random()<self.spec['dropout']:
            return
        self.renderer.update_scene(self.d,camera='wrist')
        rgb=np.clip(self.renderer.eye.render().astype(np.float32)*self.spec['light'],0,255).astype('uint8')
        self.motion_frames+=1
        for i,item in detect(rgb,self.m,self.d,np.nan,self.mount_error):
            if i not in self.order and item[0]<30:
                self.hints[i]=(self.d.time,item[1].copy())
                self.travel_observation(i,item)

    def travel_observation(self,i,item):
        pass

    @staticmethod
    def view(xy):
        return (float(np.clip(math.atan2(xy[1],xy[0]),-1.52,1.52)),
                float(np.clip(np.linalg.norm(xy)-.040,.078,.165)))

    def read(self):
        self.renderer.update_scene(self.d,camera='wrist')
        return dict(detect(self.renderer.render(),self.m,self.d,self.range_reading(),self.mount_error))

    def check_view(self,yaw,radius,local=False):
        self.scan_count+=1
        self.local_checks+=int(local)
        self.phase='Checking remembered position' if local else 'Scanning table'
        self.move(max(.28,.22+.34*abs(yaw-self.pose[0])),scan_pose(yaw,radius))
        self.wait_sensor(.08+self.spec['lag_ms']/1000)
        first=self.read()
        if not self.expected.intersection(first):
            return
        self.wait_sensor(.025)
        for i,item in self.read().items():
            if i not in self.expected or i not in first:
                continue
            old=first[i]
            if np.linalg.norm(item[1]-old[1])>.002 or math.cos(4*(item[2]-old[2]))<.96:
                self.rejected+=1
                continue
            if i not in self.found or item[0]<self.found[i][0]:
                self.found[i]=item
                self.memory[i]=item[1].copy()
                self.last_view[i]=(yaw,radius)
            self.hints.pop(i,None)

    def pull_back(self,objects):
        if not super().pull_back(objects):
            return False
        self.pull_yaw=float(self.pose[0])
        return True

    def locate(self,weights):
        start=self.d.time
        self.expected=set(range(3))-set(self.order)
        self.found={}
        visited=set()
        def visit(y,r,local=False):
            key=(round(y,3),round(r,3))
            if key in visited:
                return
            visited.add(key)
            self.check_view(y,r,local)
        # Reconfirm remembered colours. Failed grips get the first local check.
        retry=self.missed[0] if self.missed else None
        attempts={i:0 for i in self.expected}
        def local_checks():
            while not self.expected.issubset(self.found):
                choices=[]
                for i in sorted(self.expected-self.found.keys()):
                    hint=self.hints.get(i)
                    if hint and self.d.time-hint[0]>=5:
                        hint=None
                    xy=hint[1] if hint else self.memory.get(i)
                    if hint and i in self.memory and np.linalg.norm(xy-self.memory[i])<.003:
                        hint=None
                    if xy is None or attempts[i]>=3:
                        continue
                    y,r=self.view(xy)
                    if (attempts[i]==0 and not hint or attempts[i]==1 and hint) and i in self.last_view:
                        y,r=self.last_view[i]
                    choices.append((i!=retry,abs(y-self.pose[0]),i,y,r))
                if not choices:
                    break
                _,_,i,y,r=min(choices)
                if attempts[i]==2:
                    y=np.clip(y+.075*(-1 if y>0 else 1),-1.52,1.52)
                attempts[i]+=1
                visit(y,r,True)
        # After raking a distant cube in, centre its new search on the
        # pull direction and use the original calibrated scan lattice.
        if getattr(self,'pull_yaw',None) is not None:
            bearings=sorted(SCAN,key=lambda a:abs(a-self.pull_yaw))
            self.pull_yaw=None
            for y in bearings[:3]:
                if self.expected.issubset(self.found):
                    break
                visit(y,.123,True)
        local_checks()
        # Search remaining bearings, switching to a targeted check on a live hint.
        side=1 if self.pose[0]>0 else -1
        yaw_grid=list(side*np.linspace(.48,1.48,5))+list(-side*np.linspace(.48,1.48,5))
        for y in yaw_grid:
            if self.expected.issubset(self.found):
                break
            visit(y,.115)
            local_checks()
        if not self.expected.issubset(self.found):
            self.note('Expand search')
            grids=[VIEWS,[(a,.104) for a in (SCAN[1:]+SCAN[:-1])/2],
                   [(a,.138) for a in np.linspace(-1.52,1.52,23)],
                   [(a,.101) for a in np.linspace(1.52,-1.52,23)]]
            if self.rebuilding:
                grids.insert(0,[(a,.165) for a in np.linspace(1.48,-1.48,19)])
            for grid in grids:
                for y,r in grid:
                    if self.expected.issubset(self.found):
                        break
                    visit(y,r)
                    local_checks()
                if self.expected.issubset(self.found):
                    break
        self.scan_seconds+=self.d.time-start
        self.echoes=sum(item[-1] for item in self.found.values())
        return {i:predict(self.found[i],weights) for i in sorted(self.found)}


class AdaptiveEnv(RecoveryEnv):
    trial_type=AdaptiveTrial
    failures=OUT/'failures'
    train_dir=OUT/'training'

    def make_trial(self,options):
        self.prev_cost=0.
        return super().make_trial(options)

    def step(self,action):
        obs,reward,done,trunc,info=super().step(action)
        t=self.trial
        cost=min(1.,.005*t.d.time+.006*t.yaw_distance)
        reward-=cost-self.prev_cost
        self.prev_cost=cost
        return obs,reward,done,trunc,info
