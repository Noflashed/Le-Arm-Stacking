"""LeArm AI contact experiment. SI units. No hardware interface."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import time
from contextlib import nullcontext

import mujoco as mj
import numpy as np

# Approximate pivot centres from the second assembly in HiWonder's Rhino drawing.
BASE, OFFSET, UPPER, FORE, TOOL = .094, .010, .104, .088, .162
HIGH = .076


def radius(riser):
    return .129 if riser else .109

OPEN, PAD = .026, .004
PICKS = (-.85, .85, -1.52)
COLOURS = ("0.93 .16 .12", ".04 .69 .42", ".09 .42 .98")


def scene(edge, count, error, mass, softness, riser):
    fingers = ""
    for side in (-1, 1):
        fingers += f"""
        <body gravcomp="1">
          <joint name="{'left' if side == -1 else 'right'}" type="slide" axis="0 {side} 0" range=".006 .030" damping="4" armature=".005"/>
          <geom type="box" pos="0 {side*PAD} {TOOL}" size=".005 {PAD} .010"
                mass=".015" rgba=".13 .17 .22 1" friction="1.4 .002 .0001"/>
        </body>"""
    cubes = ""
    for i, angle in enumerate(PICKS[:count]):
        x, y = radius(riser)*math.cos(angle), radius(riser)*math.sin(angle)
        cubes += f"""
        <body name="cube{i}" pos="{x} {y+error} {edge/2}">
          <freejoint/>
          <geom name="block{i}" type="box" size="{edge/2} {edge/2} {edge/2}"
                mass="{mass}" priority="1" solref="{softness} 1" solimp=".65 .93 .002" friction=".95 .003 .0001" rgba="{COLOURS[i]} 1"/>
        </body>"""
    return f"""<mujoco model="LeArm AI | contact test">
    <compiler angle="radian"/>
    <option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="20"/>
    <default>
      <geom rgba=".16 .22 .31 1" solref=".004 1" solimp=".95 .99 .001"/>
      <joint damping=".1" armature=".002"/>
      <position kp="160" kv="1.8"/>
    </default>
    <visual><headlight ambient=".52 .52 .52" diffuse=".6 .6 .6"/></visual>
    <asset>
      <texture type="skybox" builtin="gradient" rgb1=".21 .32 .45" rgb2=".56 .66 .75" width="256" height="256"/>
      <texture name="grid" type="2d" builtin="checker" rgb1=".32 .39 .45" rgb2=".37 .44 .5" width="256" height="256"/>
      <material name="mat" texture="grid" texrepeat="10 10"/>
    </asset>
    <worldbody>
      <light pos=".3 -.3 .7" dir="-.4 .4 -1"/>
      <geom name="table" type="plane" size=".55 .55 .01" material="mat" rgba="1 1 1 1"/>
      <site type="box" pos="{radius(riser)} 0 .0001" size=".026 .026 .0001" rgba="1 .72 .14 .8"/>
      <geom type="cylinder" size=".080 .002" pos="0 0 {riser+.006}"/>
      <geom type="box" size=".068 .060 .019" pos="-.133 0 {riser+.022}"/>
      <geom type="cylinder" size=".061 .029" pos="0 0 {riser+.029}"/>
      <body gravcomp="1" pos="0 0 {BASE+riser}">
        <joint name="yaw" axis="0 0 1" range="-1.6 1.6"/>
        <geom type="box" size=".029 .025 .018" pos="0 0 -.018" rgba=".11 .47 .83 1"/>
        <body gravcomp="1" pos="{OFFSET} 0 0">
          <joint name="shoulder" axis="0 1 0" range="-1.6 1.6"/>
          <geom type="capsule" size=".014" fromto="0 0 0 0 0 {UPPER}"/>
          <body gravcomp="1" pos="0 0 {UPPER}">
            <joint name="elbow" axis="0 1 0" range="0 2.5"/>
            <geom type="cylinder" size=".019 .023" euler="1.5708 0 0" rgba=".11 .47 .83 1"/>
            <geom type="capsule" size=".012" fromto="0 0 0 0 0 {FORE}"/>
            <body gravcomp="1" pos="0 0 {FORE}">
              <joint name="pitch" axis="0 1 0" range="0 2.65"/>
              <geom type="cylinder" size=".019 .023" euler="1.5708 0 0" rgba=".11 .47 .83 1"/>
              <geom type="cylinder" size=".015 .029" pos="0 0 .034"/>
              <body gravcomp="1">
                <joint name="roll" axis="0 0 1" range="-1.6 1.6"/>
                <geom type="box" size=".025 .027 .021" pos=".017 0 .093"/>
                <geom type="box" size=".011 .032 .006" pos="0 0 {TOOL-.050}" rgba=".75 .8 .85 1"/>
                {fingers}
              </body>
            </body>
          </body>
        </body>
      </body>
      {cubes}
    </worldbody>
    <actuator>
      <position joint="yaw"/><position joint="shoulder"/><position joint="elbow"/>
      <position joint="pitch"/><position joint="roll"/>
      <position joint="left" kp="1200" kv="5"/><position joint="right" kp="1200" kv="5"/>
    </actuator>
    </mujoco>"""


def angles(yaw, height, gap, riser):
    """Vertical tool at a constant radius, fingers aligned with world Y."""
    x, z = radius(riser) - OFFSET, height + TOOL - BASE - riser
    elbow = math.acos((x*x + z*z - UPPER**2 - FORE**2)/(2*UPPER*FORE))
    shoulder = math.atan2(x, z) - math.atan2(FORE*math.sin(elbow), UPPER+FORE*math.cos(elbow))
    return [yaw, shoulder, elbow, math.pi-shoulder-elbow, yaw, gap, gap]


def trajectory(edge, count, clearance, high):
    closed = edge/2 - .0006
    for i, yaw in enumerate(PICKS[:count]):
        yield .95, (yaw, high, OPEN)
        yield .75, (yaw, edge/2, OPEN)
        yield .35, (yaw, edge/2, closed)
        yield .8, (yaw, high, closed)
        yield 1.25, (0, high, closed)
        release = edge*(i+.5) + clearance
        yield .8, (0, release, closed)
        yield .35, (0, release, OPEN)
        yield .65, (0, high, OPEN)
    park = 1. if count == 3 else 0.
    high = high if count == 3 else .092
    yield .95, (park, high, OPEN)
    yield 3., (park, high, OPEN)


def cad(xml, riser):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    parts = {"base": world}
    for body in world.iter("body"):
        joint = body.find("joint")
        if joint is not None:
            parts[joint.get("name")] = body
    for body in parts.values():
        for geom in body.findall("geom"):
            if geom.get("name") != "table":
                geom.set("rgba", "0 0 0 0")
    colours = dict(black=".135 .155 .19", blue=".06 .43 .95", gold=".85 .58 .19",
                   steel=".68 .73 .79", white=".9 .93 .96", green=".04 .5 .26")
    folder = Path(__file__).parent.resolve() / "meshes"
    # Lens bracket is bolted to the pitch housing, upstream of gripper roll.
    parts['camera'] = parts['pitch']
    colours.update(lens=".08 .43 .61", screen=".05 .12 .16")
    for part, body in parts.items():
        files = sorted(folder.glob(part+"_*.stl"))
        if not files:
            raise FileNotFoundError("Run simulation/extract.py with the official LeArm.3dm first")
        for path in files:
            colour = path.stem.split("_")[1]
            ET.SubElement(root.find("asset"), "mesh", name=path.stem, file=path.as_posix(),
                          inertia="shell")
            ET.SubElement(body, "geom", type="mesh", mesh=path.stem, mass="0",
                          pos=f"0 0 {riser if part == 'base' else 0}",
                          contype="0", conaffinity="0", rgba=colours[colour]+" 1")
    if riser:
        ET.SubElement(world, "geom", type="box", size=f".12 .062 {riser/2}",
                      pos=f"-.081 0 {riser/2}", rgba=".32 .36 .41 1")
    return ET.tostring(root, encoding="unicode")


def run(args):
    edge = args.edge / 1000
    riser = args.riser / 1000
    high = HIGH if args.blocks < 3 else .138
    xml = scene(edge, args.blocks, args.offset/1000, args.grams/1000, args.softness/1000, riser)
    model = mj.MjModel.from_xml_string(cad(xml, riser))
    data = mj.MjData(model)
    start = np.array([0., high, OPEN])
    data.qpos[:7] = data.ctrl[:] = angles(*start, riser)
    mj.mj_forward(model, data)
    window = nullcontext()
    if args.view:
        import mujoco.viewer
        window = mujoco.viewer.launch_passive(model, data)
    with window as viewer:
        if viewer:
            viewer.cam.lookat[:] = [.01, 0, .115+riser/2]
            viewer.cam.distance = .66
            viewer.cam.azimuth = 130
            viewer.cam.elevation = -21
        clock = time.monotonic()
        interference = False
        first_cube = model.geom("block0").id
        worst = np.zeros(args.blocks)
        targets = np.array([[radius(riser), 0, edge*(i+.5)] for i in range(args.blocks)])
        for seconds, end in trajectory(edge, args.blocks, args.release/1000, high):
            steps = round(seconds/model.opt.timestep)
            settling = seconds == 3.
            for step in range(1, steps+1):
                u = step/steps
                pose = start + (np.array(end)-start)*u*u*(3-2*u)
                data.ctrl[:] = angles(*pose, riser)
                mj.mj_step(model, data)
                for contact in data.contact:
                    a, b = sorted((contact.geom1, contact.geom2))
                    if b < first_cube or (settling and 0 < a < first_cube):
                        interference = True
                if settling:
                    errors = np.linalg.norm(data.xpos[-args.blocks:] - targets, axis=1)
                    worst = np.maximum(worst, errors)
                if viewer and step % 16 == 0:
                    if not viewer.is_running():
                        return None
                    viewer.sync()
                    time.sleep(max(0, clock + data.time - time.monotonic()))
            start = np.array(end)
        print('Final centres (mm):', np.round(data.xpos[-args.blocks:]*1000, 2))
        print('Worst centre errors over final 3 s (mm):', np.round(worst*1000, 2))
        if interference:
            print("Arm collision or external support detected")
        passed = not interference and bool(np.all(worst < .003))
        print('PASS' if passed else 'FAIL')
        return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--view', action='store_true')
    parser.add_argument('--blocks', type=int, choices=[1,2,3], default=2)
    parser.add_argument('--edge', type=float, default=40, choices=[40], help='foam cube edge in mm')
    parser.add_argument('--offset', type=float, default=0, help='pickup Y error in mm')
    parser.add_argument('--release', type=float, default=1, help='release clearance in mm')
    parser.add_argument('--grams', type=float, default=3, help='mass of one foam cube in grams')
    parser.add_argument('--softness', type=float, default=8, help='contact time constant in ms')
    parser.add_argument('--riser', type=int, choices=[0, 60], default=0, help='base elevation in mm')
    args = parser.parse_args()
    if args.blocks == 3 and not args.riser:
        parser.error('Third layer exceeds vertical reach. Try --blocks 3 --riser 60.')
    if not 0 <= args.release <= 9 or not abs(args.offset) <= 20:
        parser.error('Use 0-9 mm release, +/-20 mm offset')
    if not 0.1 <= args.grams <= 50 or not 2 <= args.softness <= 30:
        parser.error('Use 0.1-50 grams and 2-30 ms softness')
    if run(args) is False:
        raise SystemExit(1)
