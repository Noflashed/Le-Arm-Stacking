"""Read only. Fit one fixed wrist pose and cube-top plane per CSV."""
import argparse
import csv
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np

PATTERN = re.compile(r'colour=(\d+) pixel_x=(-?\d+) pixel_y=(-?\d+) range_mm=(-?\d+)')
HEADER = ['type','split','a_mm','b_mm','colour','x_px','y_px','raw_mm','sample']


def capture(port,path):
    import serial
    # Opening a serial connection can reset some boards. Use only the dry-run sketch.
    with serial.Serial(port,9600,timeout=1) as device, path.open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow(HEADER)
        print('One pose per file. Type camera fit X Y ID or range fit DISTANCE.')
        print('Use check instead of fit for independent points. Type done to finish.')
        while True:
            fields=input('Point > ').strip().lower().split()
            if fields==['done']:
                return
            try:
                kind,split=fields[:2]
                if split not in ('check','fit'):
                    raise ValueError
                if kind=='camera' and len(fields)==5:
                    a,b,colour=float(fields[2]),float(fields[3]),int(fields[4])
                    if colour not in (1,2,3):
                        raise ValueError
                elif kind=='range' and len(fields)==3 and float(fields[2])>0:
                    a,b,colour=float(fields[2]),0.,0
                else:
                    raise ValueError
                if not np.isfinite([a,b]).all():
                    raise ValueError
            except ValueError:
                print('Examples: camera fit 130 -40 1   |   range check 140')
                continue
            device.reset_input_buffer()
            readings=[]
            deadline=time.monotonic()+15
            while len(readings)<20 and time.monotonic()<deadline:
                match=PATTERN.search(device.readline().decode(errors='ignore'))
                if match:
                    readings.append(list(map(int,match.groups())))
            if len(readings)<20:
                print('No complete burst. Check the port and updated CubeProbe output.')
                continue
            valid=[row for row in readings if (row[0]==colour if kind=='camera' else row[3]>0)]
            if len(valid)<16:
                print('Too few valid readings. Check lighting, target or beam and repeat.')
                continue
            for n,(cid,u,v,mm) in enumerate(valid):
                out.writerow([kind,split,a,b,cid,u,v,mm,n])
            f.flush()
            print('Valid polls',len(valid),'Median x, y, range',np.median(valid,axis=0)[1:])


def fit(path):
    points={}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            key=(r['type'],r['split'],float(r['a_mm']),float(r['b_mm']))
            values=[float(r[k]) for k in ('x_px','y_px','raw_mm')]
            points.setdefault(key,[]).append(values)
    result={}
    for kind in ('camera','range'):
        groups={s:[] for s in ('fit','check')}
        seen=set()
        for (typ,split,a,b),values in points.items():
            if typ!=kind:
                continue
            if (a,b) in seen:
                raise ValueError('Keep fit and check positions separate')
            seen.add((a,b))
            x,y,d=np.median(values,axis=0)
            groups[split].append([a,b,x,y,d])
        if not seen:
            continue
        if len(groups['fit']) < (9 if kind=='camera' else 4) or len(groups['check'])<2:
            raise ValueError(f'{kind} needs more distinct fit or check points')
        train,check=map(np.array,(groups['fit'],groups['check']))
        if kind=='camera':
            H,_=cv2.findHomography(train[:,2:4],train[:,:2],0)
            if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3:
                raise ValueError('Camera points must span a 2D grid')
            pred=cv2.perspectiveTransform(check[:,None,2:4].copy(),H)[:,0,:]
            error=np.linalg.norm(pred-check[:,:2],axis=1)
            params={'pixel_to_plane_mm':H.tolist()}
        else:
            if np.ptp(train[:,4])<1:
                raise ValueError('Range did not vary')
            gain,bias=np.polyfit(train[:,4],train[:,0],1)
            if gain<=0:
                raise ValueError('Expected increasing range')
            error=np.abs(check[:,4]*gain+bias-check[:,0])
            params={'gain':float(gain),'bias_mm':float(bias)}
        result[kind]=dict(params,check_errors_mm=error.tolist(),max_error_mm=float(error.max()))
    if not result:
        raise ValueError('No usable points')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('--port',help='Read dry-run data on this port, creating a new file')
    args=parser.parse_args()
    if args.port:
        capture(args.port,args.csv)
    else:
        report=json.dumps(fit(args.csv),indent=2,allow_nan=False)
        print(report)
        args.csv.with_suffix('.calibration.json').write_text(report)
