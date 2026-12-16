"""Sensor-based grasp planning and recovery. Distances in metres."""
import math
import cv2
import numpy as np
import mujoco as mj
from sensors import (ROOT,TARGET, OPEN, NAMES, WIDTH, HEIGHT, VIEWS, SCAN, scan_pose,
                     predict, sonar, estimate_mount)
from policy import Trial, moves
from gentle import SOFT_GAP, TOUCH_N
from scenarios import setup,disturbance

CENTRE = np.array([TARGET,0.])


def axes(angle):
    c,s = math.cos(angle),math.sin(angle)
    return np.array([[c,s],[-s,c]])


def clearance(xy,angle,others):
    # Test both swept pad rectangles against each oriented square (separating axes).
    frame = axes(angle)
    margin = .10
    for point,a in others:
        basis = axes(a)
        normals = np.vstack((frame,basis))
        extent = np.abs(normals@frame.T)@[.005,.0075]+np.abs(normals@basis.T)@[.020,.020]
        for sign in (-1,1):
            pad = xy+sign*.027*frame[1]
            margin = min(margin,np.max(np.abs(normals@(point-pad))-extent))
    return margin


def plans(objects):
    choices = []
    for i,(xy,a) in objects.items():
        yaw = math.atan2(xy[1],xy[0])
        if not .116 < np.linalg.norm(xy) < .187 or abs(yaw)>1.57:
            continue
        obstacles = [item for j,item in objects.items() if j!=i]+[(CENTRE,0)]
        for k in range(-3,4):
            angle = a+k*math.pi/2
            roll = yaw-angle
            if abs(roll)>1.56:
                continue
            gap = clearance(xy,angle,obstacles)
            if gap>.002:
                choices.append((gap-.006*abs(roll)-.002*abs(yaw),i,roll))
    return sorted(choices,reverse=True)


def stable(centres):
    # Project the equal-mass centre of the supported cubes onto every interface.
    for i,p in enumerate(centres):
        if np.linalg.norm(p-CENTRE)>.009:
            return False
        if i and (np.linalg.norm(p-centres[i-1])>.006 or
                  np.linalg.norm(np.mean(centres[i:],axis=0)-centres[i-1])>.010):
            return False
    return True


def surface(t,level,held=False):
    """Read upper face. During carriage the near edge can be hidden by the gripper."""
    t.renderer.update_scene(t.d,camera='wrist')
    rgb=t.renderer.render().astype(float)
    cam=t.d.camera('wrist')
    rot=cam.xmat.reshape(3,3)
    f=HEIGHT/2/np.tan(np.deg2rad(t.m.cam_fovy[0]/2))
    candidates=[]
    for i in range(3):
        if held and i==t.active_cube:
            continue
        mask=rgb[:,:,i]>np.max(np.delete(rgb,i,axis=2),axis=2)+32
        if i==0:
            mask &= rgb[:,:,1]<.64*rgb[:,:,0]
        contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c)<250:
                continue
            u,v=c[:,0].T
            rays=np.stack([(u+.5-WIDTH/2)/f,(HEIGHT/2-v-.5)/f,-np.ones(len(u))],1)@rot.T
            pts=cam.xpos+t.mount_error*rot[:,1]+rays*((level*t.edge_size-cam.xpos[2])/rays[:,2:3])
            lo,hi=pts[:,:2].min(0),pts[:,:2].max(0)
            w,h=hi-lo
            if not (.012 if held else .034)<w<.050 or not .034<h<.050:
                continue
            xy=(lo+hi)/2
            if held and w<.038:
                xy[0]=hi[0]-.020
            if np.linalg.norm(xy-CENTRE)<.026:
                candidates.append((cv2.contourArea(c),i,xy))
    if candidates:
        _,i,p=max(candidates,key=lambda c:c[0])
        return i,p
    return None


class EdgeTrial(Trial):
    edge_size=.04
    grip_gap=SOFT_GAP
    blind=False

    def range_reading(self):
        return sonar(self.m,self.d,self.rng)

    def grip_ok(self):
        return not np.any(-self.d.actuator_force[-2:]<.01)

    def face(self,layer,held=False):
        return surface(self,layer,held)

    def __init__(self,m,renderer,seed,case='normal',viewer=None):
        super().__init__(m,renderer,seed,viewer)
        self.order=[]
        self.centres=[]
        self.events=[]
        self.active_cube=0
        self.support_z=0.
        self.retries=0
        self.rebuilding=False
        self.pulls=0
        self.aligned=False
        self.absolute_mm=None
        setup(self,seed,case)

    def note(self,text):
        self.phase=text
        self.events.append(text)

    def pause_control(self):
        if self.residual:
            self.residual.active=False

    def stationary_echoes(self):
        if hasattr(self,'wait_sensor'):
            self.wait_sensor(.02+self.spec['lag_ms']/1000)
            self.range_reading()
            self.wait_sensor(.01+self.spec['lag_ms']/1000)
        echoes=[]
        for _ in range(7):
            self.move(.02,self.pose)
            echoes.append(self.range_reading())
        echoes=[e for e in echoes if np.isfinite(e)]
        return echoes

    def filtered_distance(self):
        echoes=self.stationary_echoes()
        return np.median(echoes) if len(echoes)>=3 else np.nan

    def position_for_inspection(self):
        self.move(.92,(0,.069,.126,0,OPEN))
        self.move(.15,self.pose)

    def inspect(self):
        self.pause_control()
        self.phase='Checking tower'
        self.position_for_inspection()
        distance=self.filtered_distance()
        if not np.isfinite(distance):
            return 'range uncertain'
        z=self.d.site('sonar').xpos[2]-distance
        if not np.isfinite(z):
            return 'range uncertain'
        n=round(z/self.edge_size)
        if n<0 or n>3 or abs(z-n*self.edge_size)>.003:
            return 'height uncertain'
        if n==0:
            if self.order:
                self.rebuilding=True
                self.note('Rebuild from table')
            self.order.clear()
            self.centres.clear()
            self.support_z=0.
            return
        top=self.face(n)
        if top is None:
            return 'unverified face'
        i,p=top
        if n==1 and self.order!=[i]:
            self.rebuilding=bool(self.order)
            self.note('Recover remaining base' if self.order else 'Recognised existing base')
            self.order=[i]
            self.centres=[p]
        if n!=len(self.order) or self.order[-1]!=i:
            return 'unstable or unknown layers'
        self.centres[-1]=p
        self.support_z=z
        self.measurements.append([*p,z])
        if not stable(self.centres):
            return 'unstable tower'

    def locate(self,weights):
        self.phase='Scanning table'
        self.found={}
        self.scan(VIEWS,self.found)
        expected=set(range(3))-set(self.order)
        if not expected.issubset(self.found):
            self.scan([(a,.104) for a in (SCAN[1:]+SCAN[:-1])/2],self.found)
        self.recover_views(expected)
        return {i:predict(self.found[i],weights) for i in expected if i in self.found}

    def recover_views(self,expected):
        if self.rebuilding and not expected.issubset(self.found):
            self.note('Search beyond pickup zone')
            for yaw in np.linspace(1.48,-1.48,15):
                self.move(.42,(yaw,.165,.084,0,OPEN))
                self.move(.08,self.pose)
                from sensors import observe
                _,_,items=observe(self.m,self.d,self.renderer,self.rng,self.mount_error)
                for i,item in items.items():
                    if i not in self.found or item[0]<self.found[i][0]:
                        self.found[i]=item
            self.move(.7,(-1.48,.125,.105,0,OPEN))

    def pickup_path(self,xy,a,layer,drift):
        return list(moves(xy,a,layer,drift))

    def withdrawal(self,layer,parking):
        return .92, .087 if parking else .138

    def lift(self,i,xy,a,roll,goal,z,drift):
        layer=len(self.order)
        self.active_cube=i
        self.note('Pick '+NAMES[i])
        path=self.pickup_path(xy,a,layer,drift)
        for j,(duration,end) in enumerate(path[:6]):
            if self.residual:
                self.residual.phase(layer,j,xy,a,goal,z)
            gap=self.grip_gap if j>=3 else OPEN
            fault={3:'miss',4:'slip'}.get(j)
            if fault in self.faults and fault not in self.injected:
                self.injected.add(fault)
                gap=OPEN
            self.move(duration,(*end[:3],roll if j in (1,2,3,4) else 0.,gap))
            if j>=3 and not self.grip_ok():
                return False
        return True

    def retreat(self):
        self.pause_control()
        y,r,h,roll,_=self.pose
        self.move(.32,(y,r,h,roll,OPEN))
        self.move(.65,(y,r,max(h,min(.09,math.sqrt(.190**2-(r-.010)**2)-.008)),roll,OPEN))
        self.move(.85,(y,TARGET,.125,0,OPEN))

    def placement_target(self,goal):
        return goal

    def release(self,i,xy,a,goal,z,drift,parking=False):
        layer=len(self.order)
        def phase(j):
            if self.residual and not parking:
                self.residual.phase(layer,j,xy,a,goal,z)
        phase(6)
        if layer and not parking:
            disturbance(self,layer,'carry')
            self.phase='Rechecking support in transit'
            self.move(1.25,(0,.086,.135,0,self.grip_gap))
            self.move(.16,self.pose)
            top=self.face(layer,True)
            if top is None or top[0]!=self.order[-1]:
                return 'lost support'
            if not stable(self.centres[:-1]+[top[1]]):
                return 'unsafe drift'
            if np.linalg.norm(top[1]-goal)>.001:
                self.note('Corrected in flight')
                goal=top[1]
                self.measurements.append([*goal,z])
                self.centres[-1]=goal
        if layer and not parking:
            goal=self.placement_target(goal)
        yaw=math.atan2(goal[1],goal[0]-drift)
        r=math.hypot(goal[0]-drift,goal[1])
        def at(h,gap=self.grip_gap):
            return (yaw,r,h,yaw,gap)
        self.move(.85 if layer else 1.25,at(.128 if not parking else .086))
        if not self.grip_ok():
            return 'dropped'
        h=z+.024
        phase(7)
        self.move(.92,at(h+.005))
        self.phase='Gentle placement'
        self.probe=layer
        self.parking=parking
        self.descending=True
        phase(8)
        if self.blind:
            # Encoder-only mode: release just above estimated support without a contact trigger.
            self.move(1.9,at(h+.001))
        else:
            self.move(2.65,at(h-.002))
        self.descending=False
        if not self.blind and not self.touched:
            self.probe=None
            return 'no contact'
        phase(9)
        self.move(.55,at(self.pose[2],OPEN))
        self.probe=None
        self.touched=False
        phase(10)
        duration,height=self.withdrawal(layer,parking)
        self.move(duration,at(height,OPEN))
        phase(-1)
        self.move(.20,self.pose)
        if not parking:
            self.order.append(i)
            self.centres.append(goal)
        return None

    def nudge(self,objects):
        """Slide a pad through a measured gap and open the gap by about 16 mm."""
        for i,(p,a) in objects.items():
            for j,(q,b) in objects.items():
                dist=np.linalg.norm(p-q)
                if not .0515<dist<.0555:
                    continue
                unit=(p-q)/dist
                if np.linalg.norm(p+.024*unit-CENTRE)<.077:
                    continue
                angle=math.atan2(unit[1],unit[0])-math.pi/2
                yaw=math.atan2(p[1],p[0])
                angle+=round((yaw-angle)/math.pi)*math.pi
                if abs(yaw-angle)>1.4 or abs(math.sin(4*(angle-a)))>.08:
                    continue
                # A stationary 44 mm opening leaves room for an 8 mm pad in the gap.
                if min(np.linalg.norm(p+sign*.026*unit-q) for sign in (-1,1))<.025:
                    continue
                if any(np.linalg.norm(other-p)<.075 for k,(other,_) in objects.items()
                       if k not in (i,j)):
                    continue
                if abs(math.sin(4*(angle-b)))>.08:
                    continue
                def pose(x,h):
                    r=np.linalg.norm(x)
                    y=math.atan2(x[1],x[0])
                    return (y,r,h,y-angle,.022)
                end=p+.018*unit
                if max(np.linalg.norm(end),np.linalg.norm(p))>.163 or abs(pose(end,0)[0])>1.5:
                    continue
                self.note('Nudge '+NAMES[i])
                self.move(1.2,pose(p,.082))
                self.move(.85,pose(p,.024))
                self.move(.8,pose(end,.024))
                self.move(.65,pose(end,.082))
                return True
        return False

    def pull_back(self,objects):
        """Rake inward using pitched, nearly closed pads. No cube pose writes."""
        for i,(p,_) in objects.items():
            r=np.linalg.norm(p)
            yaw=math.atan2(p[1],p[0])
            if not .186<=r<=.238 or abs(yaw)>1.53:
                continue
            u=p/r
            obstacles=[CENTRE]+[q for j,(q,_) in objects.items() if j!=i]
            if any(np.linalg.norm(q-u*np.clip(q@u,.161,r+.04))<.065 for q in obstacles):
                continue
            waypoints=[(.96,(yaw,.14,.09,0,.007,0)),
                       (1.2,(yaw,r+.040,.068,0,.007,.55)),
                       (.8,(yaw,r+.040,.021,0,.007,.55)),
                       (1.6,(yaw,.196,.021,0,.007,.42)),
                       (.75,(yaw,.196,.074,0,.007,.42)),
                       (.9,(yaw,.14,.09,0,OPEN,0))]
            from sensors import ik
            start=np.r_[self.pose,0.]
            try:
                for _,end in waypoints:
                    for sample in np.linspace(start,end,41):
                        joints=np.array(ik(sample))
                        if np.any(joints<self.m.jnt_range[:7,0]) or np.any(joints>self.m.jnt_range[:7,1]):
                            return False
                    start=end
            except ValueError:
                return False
            self.note('Pull back '+NAMES[i])
            self.pose=np.r_[self.pose,0.]
            for seconds,end in waypoints:
                self.move(seconds,end)
            self.pose=self.pose[:5]
            self.pulls+=1
            return True
        return False

    def choose_plan(self,options):
        return options[0]

    def run(self,weights):
        self.move(.35,self.pose)
        # Calibrate only on a visible empty marker.
        self.move(1.2,scan_pose(0))
        self.move(.12,self.pose)
        self.renderer.update_scene(self.d,camera='wrist')
        offset=estimate_mount(self.renderer.render(),self.m,self.d,self.mount_error)
        if offset is not None and abs(offset)>.001:
            self.mount_error-=offset
        separated=False
        for turn in range(10):
            failure=self.inspect()
            if failure:
                return failure
            layer=len(self.order)
            if layer==3:
                break
            objects=self.locate(weights)
            if len(objects)!=3-layer:
                return 'missing cube'
            options=plans(objects)
            if not separated and not layer and self.nudge(objects):
                separated=True
                continue
            if not options:
                if self.rebuilding and self.pulls<2 and self.pull_back(objects):
                    continue
                return 'no clear approach'
            _,i,roll=self.choose_plan(options)
            p,a=objects[i]
            goal=self.centres[-1].copy() if layer else CENTRE.copy()
            z=self.support_z
            drift=weights['drift'][layer]
            parking=False
            if not layer and not separated and any(np.linalg.norm(u-v)<.047
                    for u,_ in objects.values() for v,_ in objects.values() if u is not v):
                # Move a graspable end cube to an unoccupied staging point.
                for _,k,rot in options:
                    if not any(j!=k and np.linalg.norm(objects[k][0]-q)<.047
                               for j,(q,_) in objects.items()):
                        continue
                    for theta in (-1.15,1.15,-.55,.55):
                        spot=.143*axes(theta)[0]
                        if min(np.linalg.norm(spot-q) for q,_ in objects.values())>.078:
                            parking=True
                            goal=spot
                            i,roll=k,rot
                            p,a=objects[i]
                            self.note('Separate to staging area')
                            break
                    if parking:
                        break
            if not self.lift(i,p,a,roll,goal,z,drift):
                self.note('Grip lost - rescan')
                self.retreat()
                self.retries+=1
                if self.retries>2:
                    return 'grip retries exhausted'
                continue
            failure=self.release(i,p,a,goal,z,drift,parking)
            if failure=='dropped' and self.retries<2:
                self.note('Recover dropped cube')
                self.retreat()
                self.retries+=1
                continue
            if failure:
                return failure
            if parking:
                separated=True
            else:
                disturbance(self,len(self.order),'after')
        else:
            return 'recovery limit'
        self.pause_control()
        self.phase='Scoring tower'
        self.move(.95,(.85,TARGET,.138,0,OPEN))
        # Score physical order independently of colour. Keep absolute error separately.
        self.targets=self.targets[np.argsort(self.order)]
        self.relative=0.
        self.tilt=0.
        self.move(5.,self.pose,scoring=True)
        self.absolute_mm=1000*self.worst.max()
        self.aligned=self.relative<.003 and self.tilt<.09
        if self.collision:
            return 'collision'
        if not self.aligned:
            return 'alignment'
        return 'pass' if self.absolute_mm<9 else 'position'


BASELINE = ROOT/'baseline_100k'
EDGE = ROOT/'edge_run'
COMBO = ROOT/'combo_run'


def frozen_weights():
    with np.load(BASELINE/'grasp.npz',allow_pickle=False) as f:
        return dict(f,drift=np.load(BASELINE/'release.npy',allow_pickle=False))
