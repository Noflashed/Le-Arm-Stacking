"""V8. Select a clear pickup and plan its approach with the V7 PPO interface."""
import math
import hashlib
import json
import numpy as np
from motion import MotionEnv, MotionTrial, install, OBS, weights, verify_base as grip_digest
from sensors import ROOT, OPEN, TARGET, scan_pose

RUN=ROOT/'v8'
TRAIN=RUN/'training'
FAILURES=RUN/'failures'
BASE=RUN/'baselines/v7_400k.zip'
ORIGINAL=RUN/'baselines/original.zip'


def verify_base():
    manifest=json.loads((BASE.parent/'sha256.json').read_text())
    for f in (ORIGINAL,BASE):
        if hashlib.sha256(f.read_bytes()).hexdigest()!=manifest[f.stem]:
            raise ValueError('Changed baseline '+f.name)
    if grip_digest()!=manifest['original']:
        raise ValueError('Unexpected grip policy')
    return manifest[BASE.stem]


class RouteTrial(MotionTrial):
    def __init__(self,*args):
        super().__init__(*args)
        self.sightings={}
        self.shortcuts=0
        self.fused=0
        self.reroutes=0
        self.height_action=np.zeros(3)
        self.heights=[]

    def request(self,slot,values):
        # MotionTrial uses indices 1, 5 and 6. Reserve 9 and 10 for discrete
        # planning events without changing either PPO tensor shape.
        obs=np.zeros(OBS,dtype=np.float32)
        obs[slot]=1
        obs[0]=len(self.order)-1
        obs[11:11+len(values)]=values
        obs[33:38]=[self.pose[0]/1.6,self.pose[1]/.2,self.pose[2]/.15,
                    float(self.rebuilding),self.retries/3]
        action=np.asarray(self.navigator(np.clip(obs,-1,1)),dtype=float)
        if action.shape!=(3,) or not np.isfinite(action).all():
            raise ValueError('Invalid planning action')
        return np.clip(action,-1.,1.)

    def position_for_inspection(self):
        target=np.array([0,.069,.126,0,OPEN])
        if np.allclose(self.pose,target,atol=1e-6):
            self.shortcuts+=1
            self.wait_sensor(.06)
            return
        # Only remove dead travel. All echo filtering and face checks still run.
        dist=np.linalg.norm(self.pose[1:3]-target[1:3])
        self.move(min(.92,.32+5*dist+.4*abs(self.pose[0])),target)
        self.move(.15,self.pose)

    def travel_observation(self,i,item):
        self.sightings[i]=(self.d.time,item)

    def check_view(self,yaw,radius,local=False):
        if self.retries:
            # A disturbed grasp invalidates the reduced verification path.
            return super().check_view(yaw,radius,local)
        # Pair the latest travel exposure with a settled image. If the
        # images disagree, retain the two-frame stationary fallback.
        self.phase='Checking remembered position' if local else 'Scanning table'
        self.local_checks+=int(local)
        if (abs(self.pose[0]-yaw)<.015 and abs(self.pose[1]-radius)<.002
                and abs(self.pose[2]-.105)<.001 and self.pose[4]>=OPEN-.001):
            self.shortcuts+=1
        else:
            self.scan_count+=1
            self.move(max(.28,.22+.34*abs(yaw-self.pose[0])),scan_pose(yaw,radius))
            self.wait_sensor(.08+self.spec['lag_ms']/1000)
        first=self.read()
        pending=(self.expected-self.found.keys()).intersection(first)
        if not pending:
            return
        def accept(i,item):
            self.found[i]=item
            self.memory[i]=item[1].copy()
            self.last_view[i]=(yaw,radius)
            self.hints.pop(i,None)
        for i in sorted(pending):
            if i not in self.sightings:
                continue
            stamp,u=self.sightings[i]
            v=first[i]
            if (self.d.time-stamp<.55 and v[0]<20 and np.linalg.norm(u[1]-v[1])<.0015
                    and math.cos(4*(u[2]-v[2]))>.98):
                accept(i,v)
                self.fused+=1
        if pending.issubset(self.found):
            self.shortcuts+=1
            return
        self.wait_sensor(.025)
        for i,v in self.read().items():
            if i not in pending or i in self.found:
                continue
            if np.linalg.norm(first[i][1]-v[1])<.002 and math.cos(4*(first[i][2]-v[2]))>.96:
                accept(i,v)
            else:
                self.rejected+=1

    def locate(self,w):
        self.sightings.clear()
        self.objects=super().locate(w)
        return self.objects

    def choose_plan(self,options):
        default=super().choose_plan(options)
        if self.missed or len(options)==1:
            return default
        # Keep the highest-clearance orientation per cube. Include the trip to
        # the pickup, return to the tower and the radial reach in the cost.
        candidates={}
        features=np.zeros((3,5))
        for score,i,roll in options:
            if i in candidates or score<default[0]-.012:
                continue
            xy,_=self.objects[i]
            yaw=math.atan2(xy[1],xy[0])
            radius=np.linalg.norm(xy)
            travel=abs(yaw-self.pose[0])+abs(yaw)+5*(abs(radius-self.pose[1])+abs(radius-TARGET))
            features[i]=[1,yaw/1.6,radius/.19,travel/5,score/.05]
            candidates[i]=((score,i,roll),travel)
        if len(candidates)<2:
            return default
        preference=self.request(9,features.ravel())
        chosen=max(candidates.values(),key=lambda c:c[0][0]-.007*c[1]+.009*preference[c[0][1]])[0]
        self.reroutes+=int(chosen[1]!=default[1])
        return chosen

    def pickup_path(self,xy,a,layer,drift):
        path=super().pickup_path(xy,a,layer,drift)
        radius=np.linalg.norm(xy)
        yaw=path[0][1][0]
        self.height_action=self.request(10,[yaw/1.6,radius/.19,(yaw-self.pose[0])/3,
                                            math.sin(4*a),math.cos(4*a),self.support_z/.12])
        approach,retreat,route=self.height_action
        # Keep the original extension cap. Never lower a low far-reach approach.
        cap=path[1][1][2]
        height=min(cap,max(.078,cap-.005+.005*approach))
        for j in (1,4):
            dt,pose=path[j]
            path[j]=(dt,(*pose[:2],height,*pose[3:]))
        # Interpolate a waypoint between the scan and pickup radii. At a
        # large yaw change retain clearance above a two-layer tower.
        turn=abs(yaw-self.pose[0])
        waypoint=float(np.clip(self.pose[1]+(.55+.2*route)*(radius-self.pose[1]),.09,.135))
        clearance=.118 if layer>=2 else .106
        duration=min(1.1,.38+.36*turn+3*abs(waypoint-self.pose[1]))
        path[0]=(duration,(yaw,waypoint,clearance,0,OPEN))
        if layer:
            # The next observation is at radius .086. Start moving inward
            # during the carry instead of overshooting then reversing.
            dt,pose=path[5]
            path[5]=(dt,(yaw,min(TARGET,max(.112,radius-.012)),*pose[2:]))
        self.heights.append(round(height*1000,2))
        return path

    def withdrawal(self,layer,parking):
        if parking or layer>=2:
            return super().withdrawal(layer,parking)
        height=max((layer+1)*self.edge_size+.035,.118+.008*self.height_action[1])
        return max(.76,.92*height/.138),height


class RouteEnv(MotionEnv):
    trial_type=RouteTrial
    failures=FAILURES
    train_dir=TRAIN


def failure_trial(m,eye,name):
    row=json.loads((FAILURES/(name+'.json')).read_text())
    actions=iter(np.load(FAILURES/(name+'.npy'),allow_pickle=False))
    t=RouteTrial(m,eye,row['spec'])
    install(t,lambda obs:next(actions))
    return t
