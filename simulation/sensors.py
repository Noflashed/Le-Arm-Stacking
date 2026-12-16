"""Simulated wrist sensors. Coordinates are metres/radians except the image features."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import cv2
import numpy as np
import mujoco as mj
from stack import scene, cad, BASE, OFFSET, UPPER, FORE, TOOL, OPEN

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "grasp.npz"
RISER = .060
TARGET = .129
GRIP_HEIGHT = .024  # Keep the servo housing above the base flange on close picks.
SCAN = np.linspace(-1.48, 1.48, 11)
VIEWS = [(a, .090) for a in SCAN] + [(a, .123) for a in SCAN[::-1]]
WIDTH, HEIGHT = 320, 240
NAMES = ('red', 'green', 'blue')
cv2.setNumThreads(1)


def model(grams=3., softness_ms=8.):
    root = ET.fromstring(cad(scene(.04, 3, 0, grams/1000, softness_ms/1000, RISER), RISER))
    root.find("visual/headlight").attrib.update(ambient=".40 .40 .40", diffuse=".26 .26 .26")
    wrist = root.find(".//joint[@name='roll']/..")
    # Rhino lens 915 relative to wrist axes 1573 and 1587. CAD -Y points out.
    pitch = root.find(".//joint[@name='pitch']/..")
    ET.SubElement(pitch, "camera", name="wrist", pos="-.04016982 .00086176 .05119377",
                  xyaxes="0 -1 0 -1 0 0", fovy="56")
    # Sonar position remains an estimate independent of the camera.
    ET.SubElement(wrist, "site", name="sonar", pos="-.060 .012 .092", size=".004",
                  rgba=".1 .8 .9 0")
    # Visual meshes do not reflect the beam. Use the underlying contact primitives.
    for geom in root.findall(".//geom[@contype='0']"):
        geom.set("group", "2")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class UnreachablePose(ValueError):
    """A Cartesian target lies outside the arm workspace."""


def ik(pose):
    yaw, r, h, roll, gap = pose[:5]
    tilt = pose[5] if len(pose)>5 else 0.
    x = r - OFFSET - TOOL*math.sin(tilt)
    z = h + TOOL*math.cos(tilt) - BASE - RISER
    cosine = (x*x + z*z - UPPER**2 - FORE**2)/(2*UPPER*FORE)
    if not -1 <= cosine <= 1:
        raise UnreachablePose(f'Unreachable radius {r:.5f}, height {h:.5f}')
    elbow = math.acos(cosine)
    shoulder = math.atan2(x, z) - math.atan2(FORE*math.sin(elbow), UPPER+FORE*math.cos(elbow))
    return [yaw, shoulder, elbow, math.pi-tilt-shoulder-elbow, roll, gap, gap]


def scan_pose(angle, radius=.090):
    return np.array([angle, radius, .105, 0., OPEN])


def reset(m, seed):
    """Random non-overlapping table poses in the vertical-grasp workspace."""
    rng = np.random.default_rng(seed)
    d = mj.MjData(m)
    d.qpos[:7] = d.ctrl[:] = ik(scan_pose(SCAN[0]))
    # Sample a mix of open layouts and tighter pairs without intersecting cubes.
    minimum = rng.uniform(.068, .095)
    for _ in range(2000):
        r = rng.uniform(.120, .184, 3)
        yaw = rng.uniform(-1.53, 1.53, 3)
        points = np.column_stack((r*np.cos(yaw), r*np.sin(yaw)))
        if (np.min(np.linalg.norm(points-[TARGET,0],axis=1)) > .074
                and np.min(np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)) > minimum):
            break
    else:
        raise ValueError("Could not sample a separated layout")
    for i,xy in enumerate(points):
        a = rng.uniform(-math.pi, math.pi)
        d.qpos[7+i*7:14+i*7] = [*xy, .020, math.cos(a/2), 0, 0, math.sin(a/2)]
    m.light_diffuse[0] = rng.uniform(.32, .60)
    mj.mj_forward(m, d)
    return d


def sonar(m, d, rng):
    site = d.site("sonar")
    rays = [[0,0,1]] + [[.14*np.cos(a), .14*np.sin(a), 1] for a in np.arange(8)*np.pi/4]
    hits = []
    for ray in rays:
        direction = site.xmat.reshape(3,3) @ (ray/np.linalg.norm(ray))
        distance = mj.mj_ray(m, d, site.xpos, direction, np.array([1,1,0,1,1,1],np.uint8),
                             True, -1, np.empty(1,np.int32))
        if .02 < distance < .5:
            hits.append(distance)
    return min(hits) + rng.normal(0,.001) if hits else np.nan


def detect(rgb, m, d, echo, mount_error=0.):
    """Recover a square from each colour silhouette projected onto the cube-top plane."""
    cam = d.camera("wrist")
    rotation = cam.xmat.reshape(3,3)
    focal = HEIGHT/2 / np.tan(np.deg2rad(m.cam_fovy[0]/2))
    image = rgb.astype(np.float32)
    for i in range(3):
        diff = image[:,:,i] - np.max(image[:,:,[j for j in range(3) if j != i]], axis=2)
        mask = (diff > 26) & (diff > .16*image[:,:,i])
        if i == 0:
            # The yellow target has a strong red channel too.
            mask &= image[:,:,1] < .64*image[:,:,0]
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        u,v = contour[:,0].T
        if min(u)<2 or max(u)>=WIDTH-2 or min(v)<2 or max(v)>=HEIGHT-2:
            continue
        rays = np.stack([(u+.5-WIDTH/2)/focal, (HEIGHT/2-v-.5)/focal, -np.ones(len(u))],1) @ rotation.T
        points = cam.xpos + mount_error*rotation[:,1] + rays*((.04-cam.xpos[2])/rays[:,2:3])
        rect = cv2.minAreaRect((points[:,:2]*1000).astype(np.float32))
        xy = np.array(rect[0])*.001
        if min(rect[1]) < 36 or max(rect[1]) > 51:
            continue
        if np.linalg.norm(xy-[TARGET,0]) < .061:
            continue
        a = math.radians(rect[2])
        offset = (xy-cam.xpos[:2])*1000
        dist = np.linalg.norm(offset)
        if dist > 40 or offset @ rotation[:2,1] < -12:
            continue
        # A missed beam is not a negative label. Only reward consistent echoes.
        expected = d.site('sonar').xpos[2] - .04
        supported = abs(echo-expected) < .005
        features = [*(offset/30), math.cos(4*a), math.sin(4*a),
                    (max(rect[1])-40)/4, (min(rect[1])-40)/4]
        yield i, (dist - 5*supported, xy, a, features, rect, bool(supported))


def observe(m, d, renderer, rng, mount_error=0.):
    renderer.update_scene(d, camera="wrist")
    rgb = renderer.render()
    echo = sonar(m,d,rng)
    return rgb, echo, dict(detect(rgb,m,d,echo,mount_error))


def predict(item, weights):
    _, xy, a, features, _, _ = item
    if weights is not None:
        v = np.array(features)
        for layer in range(3):
            v = weights[f'w{layer}'] @ v + weights[f'b{layer}']
            if layer < 2:
                v = np.tanh(v)
        xy = xy + v[:2]*.001
        # Retain the more accurate rectangle angle from the camera.
    return xy, a

def estimate_mount(rgb, m, d, assumed_offset):
    """Estimate one component of wrist translation using the known 52 mm target."""
    red,green,blue = rgb.astype(float).transpose(2,0,1)
    mask = ((red > 140) & (green > .65*red) & (blue < .57*green)).astype(np.uint8)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cam = d.camera('wrist')
    axis = cam.xmat.reshape(3,3)[:,1]
    focal = HEIGHT/2 / np.tan(np.deg2rad(m.cam_fovy[0]/2))
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if abs(x+w/2-WIDTH/2) > 12 or not 50 <= w <= 60 or not 50 <= h <= 60:
            continue
        depth = cam.xpos[2]-.0002
        centre = cam.xpos + axis*(assumed_offset+(HEIGHT/2-y-h/2)*depth/focal)
        return float((centre-[TARGET,0,.0002]) @ axis)
    return None
