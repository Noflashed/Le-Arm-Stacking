"""Closed-loop stacking. The force sensor is virtual and requires a hardware equivalent."""
import math
import cv2
import numpy as np
import mujoco as mj
from sensors import TARGET, WIDTH, HEIGHT, sonar, NAMES, OPEN, GRIP_HEIGHT

# Simulation tuning only. 3 g weighs about 29 mN. This threshold stops active descent.
TOUCH_N = .008
MAX_SHIFT = .005
MAX_HEIGHT_ERROR = .0025
SOFT_GAP = .01975


def read_support(t,layer):
    """Measure the top face of the last placed cube with a near-vertical wrist view."""
    t.phase = 'Checking '+NAMES[layer-1]+' support'
    t.move(.85,(0,.069,.126,0,OPEN))
    t.move(.16,t.pose)
    t.renderer.update_scene(t.d,camera='wrist')
    rgb = t.renderer.render().astype(float)
    k = layer-1
    mask = ((rgb[:,:,k] > np.max(np.delete(rgb,k,axis=2),axis=2)+28)
            & (rgb[:,:,1] < .64*rgb[:,:,0] if k==0 else True))
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Average a short burst. Use the colour check as well because the beam is broad.
    echoes = []
    for _ in range(9):
        t.move(.02,t.pose)
        echoes.append(sonar(t.m,t.d,t.rng))
    if not np.isfinite(echoes).all():
        return None
    z = t.d.site('sonar').xpos[2] - np.median(echoes)
    if abs(z-layer*.04)>MAX_HEIGHT_ERROR:
        return None
    cam = t.d.camera('wrist')
    rot = cam.xmat.reshape(3,3)
    focal = HEIGHT/2 / np.tan(np.deg2rad(t.m.cam_fovy[0]/2))
    best = max(contours,key=cv2.contourArea)
    u,v = best[:,0].T
    if min(u)<2 or max(u)>=WIDTH-2 or min(v)<2 or max(v)>=HEIGHT-2:
        return None
    rays = np.stack([(u+.5-WIDTH/2)/focal,(HEIGHT/2-v-.5)/focal,-np.ones(len(u))],1) @ rot.T
    points = cam.xpos + t.mount_error*rot[:,1] + rays*((z-cam.xpos[2])/rays[:,2:3])
    centre,dims,_ = cv2.minAreaRect((points[:,:2]*1000).astype(np.float32))
    xy = np.array(centre)/1000
    if min(dims)<36 or max(dims)>45 or np.linalg.norm(xy-[TARGET,0])>MAX_SHIFT:
        return None
    return xy,z


def normal_load(t):
    # Only cube against intended support, never finger squeeze or unrelated contacts.
    layer = t.probe
    top = t.first+layer
    base = top-1 if layer else t.m.geom('table').id
    if hasattr(t,'order'):
        top = t.first+t.active_cube
        base = t.first+t.order[-1] if layer and not t.parking else t.m.geom("table").id
    total = 0.
    for i,c in enumerate(t.d.contact):
        if (c.geom1==top and c.geom2==base) or (c.geom1==base and c.geom2==top):
            mj.mj_contactForce(t.m,t.d,i,t.wrench)
            total += t.wrench[0]
    return total


def place(t,layer,xy,angle,drift,trajectory):
    if layer:
        support = read_support(t,layer)
        if support is None:
            return 'support uncertain'
        goal,z = support
    else:
        goal,z = np.array([TARGET,0.]),0.
    t.phase = f'Layer {layer+1} / {NAMES[layer]}'
    t.measurements.append([*goal,z])
    # Retain the pickup path. The new descent and release use measured support.
    for j,(seconds,end) in enumerate(trajectory):
        if j==6:
            break
        if t.residual is not None:
            t.residual.phase(layer,j,xy,angle,goal,z)
        t.move(seconds, (*end[:4],SOFT_GAP if j>=3 else OPEN))
    if np.any(-t.d.actuator_force[-2:] < .01):
        return 'empty grip'
    yaw = math.atan2(goal[1],goal[0]-drift)
    r = math.hypot(goal[0]-drift,goal[1])
    def at(height, gap=SOFT_GAP):
        return (yaw,r,height,yaw,gap)
    def phase(index):
        if t.residual is not None:
            t.residual.phase(layer,index,xy,angle,goal,z)
    phase(6)
    t.move(1.25,at(.128))
    h = z+GRIP_HEIGHT
    phase(7)
    t.move(.92,at(h+.005))
    t.phase = 'Gentle contact / '+NAMES[layer]
    t.probe = layer
    t.descending = True
    # Move no more than 2 mm below estimated contact. Stop immediately at touch.
    phase(8)
    t.move(2.65,at(h-.002))
    t.descending = False
    if not t.touched:
        t.probe = None
        return 'no contact'
    t.touch_height.append(t.pose[2])
    phase(9)
    t.move(.55,at(t.pose[2],OPEN))
    t.probe = None
    t.touched = False
    phase(10)
    t.move(.92,at(.138,OPEN))
    phase(-1)
    return None
