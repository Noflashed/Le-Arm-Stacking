"""Extract the embedded render triangles of the serial-bus LeArm Rhino assembly."""
from pathlib import Path
import math
import struct
import numpy as np
import rhino3dm as rh

ROOT = Path(__file__).parent
OUT = ROOT / "meshes"
OUT.mkdir(exist_ok=True)
model = rh.File3dm.Read(str(ROOT / "LeArm.3dm"))
if len(model.Objects) != 2110 or model.Settings.ModelUnitSystem != rh.UnitSystem.Millimeters:
    raise ValueError("Expected HiWonder Robotic Arm Schematics.3dm (2110 objects, mm)")

# CAD Y,Z pivot and rotation of the local positive Z axis towards CAD -Y.
frames = {
    'camera': (55.76075, 229.63966, math.pi/2),
    'base': (54.5, 0, 0), 'yaw': (54.5, 94, 0),
    'shoulder': (44.5, 93.7, -math.pi/4), 'elbow': (118.1, 167.3, math.pi/4),
    'pitch': (55.8, 229.6, math.pi/2), 'roll': (55.8, 229.6, math.pi/2),
    'left': (55.8, 229.6, math.pi/2), 'right': (55.8, 229.6, math.pi/2)
}


def link(i):
    # Bracket through screen and its two screws. Object 1196 is a construction curve.
    if 907 <= i <= 1201: return 'camera'
    if i in (1492, 1551, 1552, 1510, 1511, 1512): return 'right'
    if i in (1493, 1545, 1546, 1513, 1514, 1515): return 'left'
    if i in (1484, 1485) or 1598 <= i <= 1622 or 1647 <= i <= 1652: return 'elbow'
    if 1486 <= i <= 1491 or 1562 <= i <= 1597: return 'pitch'
    if 1482 <= i <= 1561: return 'roll'
    if 1623 <= i <= 1646 or 1658 <= i <= 1674: return 'shoulder'
    if 2034 <= i <= 2067 or i in (2080,2081,2089): return 'yaw'
    if 1675 <= i <= 2109 or 1478 <= i <= 1481: return 'base'


groups = {}
for i, obj in enumerate(model.Objects):
    part = link(i)
    if not part or not isinstance(obj.Geometry, rh.Brep):
        continue
    layer = obj.Attributes.LayerIndex
    colour = {1:'white', 3:'steel', 4:'steel', 6:'gold', 9:'blue', 12:'green',
              13:'gold', 15:'lens', 16:'screen', 17:'gold'}.get(layer, 'black')
    for face in obj.Geometry.Faces:
        mesh = face.GetMesh(rh.MeshType.Render)
        if mesh is None or not len(mesh.Faces):
            continue
        vertices = np.array([(v.X,v.Y,v.Z) for v in mesh.Vertices])
        faces = np.array([(f.A,f.B,f.C,f.D) for f in mesh.Faces])
        quads = faces[faces[:,2] != faces[:,3]]
        tri = np.vstack((faces[:,:3], quads[:,[0,2,3]]))
        groups.setdefault(part+'_'+colour, []).append(vertices[tri])

for name, batches in groups.items():
    part = name.split('_')[0]
    y,z,a = frames[part]
    s,c = math.sin(a),math.cos(a)
    xyz = np.concatenate(batches)
    # Align wrist roll axis and centre the pads on their commanded inner faces.
    origin = {'camera':253.04737, 'left':236.9, 'right':267.5, 'roll':253., 'pitch':253.}.get(part,256.5)
    xyz -= [origin,y,z]
    xyz = xyz @ np.array([[0,1,0],[-c,0,-s],[-s,0,c]]) / 1000
    if len(xyz) > 4000:
        import fast_simplification
        points, indices = np.unique(xyz.reshape(-1,3).round(6), axis=0, return_inverse=True)
        points, triangles = fast_simplification.simplify(
            points, indices.reshape(-1,3).astype(np.int32), target_reduction=.70)
        xyz = points[triangles]
    normals = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
    norm = np.linalg.norm(normals,axis=1)
    good = norm > 1e-14
    records = np.zeros(good.sum(), dtype=[('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')])
    records['n'] = normals[good] / norm[good,None]
    records['v'] = xyz[good]
    with (OUT / (name+'.stl')).open('wb') as file:
        file.write(struct.pack('<80sI',b'HiWonder LeArm AI',len(records)))
        records.tofile(file)
    print(name, len(records), xyz.min((0,1)).round(3),xyz.max((0,1)).round(3))
