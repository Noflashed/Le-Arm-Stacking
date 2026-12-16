"""Local desktop controls for simulated stacking, training and regression runs."""
import json
import reliability_ui as dashboard
import random
import subprocess
import sys
import time
import tkinter as tk
from tkinter import ttk
from scenarios import CASES,COMBOS
from edge import EdgeTrial, BASELINE, EDGE, COMBO, frozen_weights
import cv2
import numpy as np
import mujoco as mj
from PIL import Image, ImageTk
from policy import Trial, load_weights
from sensors import ROOT, WIDTH, HEIGHT, NAMES, model, sonar, detect

BG, PANEL, TEXT, MUTED, ACCENT = '#101721','#1c2938','#edf4fb','#a7bcce','#54ddbc'


class Studio:
    def __init__(self, root):
        self.root = root
        root.title('LeArm AI    /    Simulation lab')
        root.configure(bg=BG)
        root.resizable(False,False)
        self.busy = False
        self.cancel = False
        self.child = None
        self.speed = tk.IntVar(value=2)
        self.seed = tk.StringVar(value='84000')
        self.scenario = tk.StringVar(value='fallen+slip')
        self.m = model()
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [.015,0,.158]
        self.cam.distance = .69
        self.cam.azimuth = 129
        self.cam.elevation = -24
        self.scene = mj.Renderer(self.m,480,640)
        self.eye = mj.Renderer(self.m,HEIGHT,WIDTH)
        self.noise = np.random.default_rng(7)
        def label(parent,text,size=11,fg=TEXT,**opts):
            return tk.Label(parent,text=text,font=('Segoe UI',size),fg=fg,
                            bg=parent['bg'],anchor='w',**opts)
        body = tk.Frame(root,bg=BG,padx=20,pady=14)
        body.pack()
        label(body,'LeArm AI    /    Stacking lab',19).grid(row=0,column=0,sticky='w')
        label(body,'SIMULATION ONLY     60 mm riser',11,ACCENT).grid(row=0,column=1,sticky='e')
        self.main = tk.Label(body,bg=BG,bd=0)
        self.main.grid(row=1,column=0,pady=12)
        side = tk.Frame(body,bg=PANEL)
        side.grid(row=1,column=1,padx=(14,0),sticky='ns',pady=12)
        label(side,' WRIST CAMERA',10,MUTED).pack(fill='x',pady=5)
        self.wrist = tk.Label(side,bg=PANEL,bd=0)
        self.wrist.pack()
        self.distance = label(side,'',12)
        self.distance.pack(fill='x',padx=10,pady=6)
        self.colours = label(side,'',11,ACCENT)
        self.colours.pack(fill='x',padx=10)
        self.metrics = label(side,'',10,MUTED)
        self.metrics.pack(fill='x',padx=10,pady=6)
        self.graph = tk.Canvas(side,bg=PANEL,width=300,height=65,highlightthickness=0)
        self.graph.pack()
        self.status = label(body,'Ready',13,ACCENT)
        self.status.grid(row=2,column=0,columnspan=2,sticky='ew')
        controls = tk.Frame(body,bg=BG)
        controls.grid(row=3,column=0,columnspan=2,sticky='ew',pady=10)
        label(controls,'Seed',10,MUTED).pack(side='left')
        tk.Entry(controls,textvariable=self.seed,width=9,font=('Consolas',12)).pack(side='left',padx=7)
        self.buttons = []
        for name,cmd in [('Randomise',self.randomise),('Run stack',self.run),
                         ('Train vision',self.train),('Classic 100',self.test),('Stop',self.stop)]:
            btn = tk.Button(controls,text=name,command=cmd,relief='flat',bg=ACCENT if name=='Run stack' else PANEL,
                            fg=BG if name=='Run stack' else TEXT,font=('Segoe UI',11),padx=14,pady=5)
            btn.pack(side='left',padx=4)
            self.buttons.append(btn)
        tk.Scale(controls,variable=self.speed,from_=1,to=6,orient='horizontal',bg=BG,fg=TEXT,
                 highlightthickness=0,troughcolor=PANEL,length=100).pack(side='left')
        label(controls,'x speed',10,MUTED).pack(side='left')
        scans=tk.Frame(body,bg=BG)
        scans.grid(row=4,column=0,sticky='w')
        for title,mode in [('V8 latest','route'),('V7 400k','motion'),('V6 adaptive',True),('V5 baseline',False)]:
            tk.Button(scans,text=title,command=lambda enabled=mode:self.scan_replay(enabled),
                      bg=ACCENT if mode else PANEL,fg=BG if mode else TEXT,relief='flat',padx=12).pack(side='left',padx=4)
        label(scans,'Same seed',10,MUTED).pack(side='left',padx=6)
        tk.Button(body,text='Reliability dashboard',command=lambda:dashboard.show(self),
                  bg=ACCENT,fg=BG,relief='flat',padx=14).grid(row=4,column=1,sticky='e')
        choices = tk.Frame(body,bg=PANEL,padx=6,pady=4)
        choices.grid(row=5,column=0,columnspan=2,sticky="ew",pady=(7,0))
        label(choices,'Scenario',10,MUTED).pack(side='left')
        self.selection = ttk.Combobox(choices,textvariable=self.scenario,values=(*COMBOS,'classic',*CASES),
                                      width=24,state='readonly',font=('Segoe UI',11))
        self.selection.pack(side='left',padx=8)
        self.selection.bind('<<ComboboxSelected>>',lambda e:self.preview())
        self.original = tk.Button(choices,text='Replay original 100k',command=lambda:self.run('original'),
                                  bg=BG,fg=TEXT,relief='flat',padx=9)
        self.original.pack(side='left')
        self.event_label=label(choices,'',10,ACCENT)
        self.event_label.pack(side='left',padx=12)
        self.run_dir = dashboard.TRAIN
        self.run_dir.mkdir(parents=True,exist_ok=True)
        self.ppo_process = None
        bar = tk.Frame(body,bg=PANEL,padx=6,pady=5)
        bar.grid(row=6,column=0,columnspan=2,sticky="ew",pady=(8,0))
        self.ppo_label = label(bar,'PPO',10,ACCENT)
        self.ppo_label.pack(fill="x")
        self.progress = tk.Canvas(bar,bg=BG,height=5,highlightthickness=0)
        self.progress.pack(fill="x",pady=5)
        for title,cmd in [('Train V8',self.start_ppo),('Pause PPO',self.pause_ppo),
                          ('Run edge',lambda:self.run('edge')),('Run combos',lambda:self.run(True)),('Compare cases',self.compare)]:
            tk.Button(bar,text=title,command=cmd,bg=BG,fg=TEXT,relief='flat',
                      padx=10,font=('Segoe UI',10)).pack(side='left',padx=3)
        self.curve = tk.Canvas(bar,width=300,height=32,highlightthickness=0,bg=BG)
        self.curve.pack(side='right')
        self.training = False
        self.refresh()
        self.preview()
        self.poll_ppo()
        root.protocol('WM_DELETE_WINDOW',self.close)

    def refresh(self):
        stats = json.loads((ROOT/'grasp.json').read_text())
        self.metrics.config(text=f"Validation XY     {stats['raw_mean_xy_mm']:.3f}  to  {stats['trained_mean_xy_mm']:.3f} mm")
        self.plot(self.run_dir/'episodes.csv')

    def plot(self,path):
        rows = path.read_text().splitlines()[1:] if path.exists() else []
        self.graph.delete('all')
        wins = 0
        rows=rows[-100:]
        for i,row in enumerate(rows):
            good = ',pass,' in row
            wins += good
            self.graph.create_rectangle(3+2.92*i,30,5+2.92*i,56,fill=ACCENT if good else '#ff8465',outline='')
        self.graph.create_text(2,12,anchor='w',text=f"Recent trials     {wins} / {len(rows)} passed",fill=TEXT,font=('Segoe UI',10))

    def trial(self):
        seed = int(self.seed.get())
        if not 0 <= seed <= 999999999:
            raise ValueError('Use a seed between 0 and 999999999')
        if self.scenario.get()!='classic':
            return EdgeTrial(self.m,self.eye,seed,self.scenario.get())
        trial = Trial(self.m,self.eye,seed)
        trial.reference = True
        trial.gentle = True
        return trial

    def preview(self):
        trial = self.trial()
        self.draw(trial)
        self.event_label.config(text='Scripted, original, edge or combo policy')
        r = np.linalg.norm(trial.d.xpos[-3:,:2],axis=1)*1000
        self.status.config(text=f'Pickup radii    /    Red {r[0]:.0f} mm     Green {r[1]:.0f} mm     Blue {r[2]:.0f} mm')

    def randomise(self):
        self.seed.set(str(random.randrange(40000,1000000)))
        self.preview()

    def picture(self,widget,frame):
        widget.photo = ImageTk.PhotoImage(Image.fromarray(frame))
        widget.config(image=widget.photo)

    def draw(self,t):
        if getattr(t,'events',None):
            self.event_label.config(text='  >  '.join(t.events[-3:])[-68:])
        self.scene.update_scene(t.d,camera=self.cam)
        self.picture(self.main,self.scene.render())
        self.eye.update_scene(t.d,camera='wrist')
        rgb = self.eye.render().copy()
        echo = sonar(self.m,t.d,self.noise)
        if t.phase == 'Scanning table':
            cam = t.d.camera('wrist')
            f = HEIGHT/2/np.tan(np.deg2rad(self.m.cam_fovy[0]/2))
            for i,item in detect(rgb,self.m,t.d,echo):
                corners = cv2.boxPoints(item[4])/1000
                local = (np.column_stack([corners,[.04]*4])-cam.xpos) @ cam.xmat.reshape(3,3)
                uv = local[:,:2]/-local[:,2:3]*[f,-f]+[WIDTH/2,HEIGHT/2]
                cv2.polylines(rgb,[uv.astype(np.int32)],True,(255,255,255),1)
                cv2.putText(rgb,NAMES[i],tuple(uv.min(0).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255))
        self.picture(self.wrist,rgb)
        self.distance.config(text=f'Ultrasonic     {1000*echo:.0f} mm' if np.isfinite(echo) else 'Ultrasonic     No echo')
        self.colours.config(text='Located     '+('   '.join(NAMES[i] for i in sorted(t.found)) or 'Scanning'))
        offset = (np.array(t.measurements[-1][:2])-[.129,0])*1000 if t.measurements else [0,0]
        self.status.config(text=f'{t.phase}    /    Peak {t.peak.max()*1000:.1f} mN    /    Support shift {offset[0]:+.1f}, {offset[1]:+.1f} mm')

        if hasattr(t,'scan_count'):
            self.status.config(text=f'{t.phase}    /    {t.d.time:.1f} s    /    {t.scan_count} scan stops    /    Peak {t.peak.max()*1000:.1f} mN')
            if hasattr(t,'memory'):
                self.colours.config(text=f'Confirmed   {len(t.found)}     /     Local checks   {t.local_checks}')
                self.event_label.config(text=f'{t.motion_frames} travel frames   /   '+(t.events[-1] if t.events else 'Finding cubes'))

        if getattr(t,'navigator',None) is not None:
            self.event_label.config(text=f"V7    Travel {t.rate:.2f}x    /    Max arc {t.max_arc*1000:.1f} mm")

        if hasattr(t,'reroutes'):
            self.event_label.config(text=f'V8   Reordered {t.reroutes}   /   Skipped {t.shortcuts}   /   Paired {t.fused}')
            height=f'{t.heights[-1]:.0f} mm' if t.heights else 'pending'
            self.colours.config(text=f'Approach {height}    /    Travel {t.rate:.2f}x')

    def frame(self,t):
        self.draw(t)
        self.root.update()
        if self.cancel:
            raise InterruptedError
        delay = (t.d.time-self.last_sim)/self.speed.get()
        time.sleep(max(0,self.last_wall+delay-time.monotonic()))
        self.last_sim,self.last_wall = t.d.time,time.monotonic()

    def lock(self,busy):
        self.selection.config(state='disabled' if busy else 'readonly')
        self.original.config(state='disabled' if busy else 'normal')
        self.busy = busy
        self.cancel = False
        for button in self.buttons[:-1]:
            button.config(state='disabled' if busy else 'normal')

    def poll_ppo(self):
        status = self.run_dir/'status.json'
        try:
            data = json.loads(status.read_text()) if status.exists() else {}
            self.training = (data.get('state')=='training' and time.time()-data['time']<30)
            state = data.get('state','ready')
            if state=='training' and not self.training:
                state = 'interrupted'
            if self.ppo_process and self.ppo_process.poll() is None:
                self.training = True
            if self.ppo_process and self.ppo_process.poll() not in (None,0):
                state = 'check trainer.log'
            step,total = data.get('step',0),data.get('total',500000)
            title = (f"V8   {state.upper()}      {step:,} / {total:,} steps      "
                     f"{data.get('wins',0)} / {data.get('episodes',0)} episodes passed      "
                     f"Reward (10) {data.get('mean_reward',0):.2f}      Saved {data.get('saved',0):,}")
            self.ppo_label.config(text=title)
            self.progress.delete('all')
            self.progress.create_rectangle(0,0,self.progress.winfo_width()*step/total,5,fill=ACCENT,width=0)
            history = self.run_dir/'episodes.csv'
            if history.exists():
                if not self.busy:
                    self.plot(history)
                values = [float(row.split(',')[3]) for row in history.read_text().splitlines()[1:][-100:]]
                self.curve.delete('all')
                if len(values)>1:
                    lo,hi = min(values),max(values)
                    pts = [(4+i*292/(len(values)-1),28-(v-lo)*24/max(hi-lo,.01)) for i,v in enumerate(values)]
                    self.curve.create_line(*pts,fill=ACCENT,width=2)
        except (ValueError,OSError,IndexError):
            pass
        self.root.after(800,self.poll_ppo)

    def start_ppo(self):
        if self.busy or self.training:
            return
        state = self.run_dir/'status.json'
        target = 500000
        if state.exists() and json.loads(state.read_text()).get('saved',0)>=target:
            self.status.config(text='V8 training complete')
            return
        with (self.run_dir/'trainer.log').open('w') as out:
            self.ppo_process = subprocess.Popen([sys.executable,'-u','ppo_train.py','--route','--steps',str(target)],
                  cwd=ROOT,stdout=out,stderr=out,creationflags=subprocess.CREATE_NO_WINDOW)
        self.training = True
        self.root.after(10000,dashboard.resume)
        self.status.config(text='PPO training in background. Closing Studio leaves it running.')

    def pause_ppo(self):
        if self.training:
            (self.run_dir/'pause').touch()
            self.status.config(text='Pause requested. Saving after the current 1,000-step rollout.')

    def compare(self):
        if not self.busy and (COMBO/'latest.zip').exists():
            self.jobs = [['edge_benchmark.py','--combo','--seed',self.seed.get()]]
            self.start()

    def run(self,use_ppo=False):
        if self.busy:
            return
        self.lock(True)
        try:
            t = self.trial()
            if use_ppo:
                from ppo_play import attach,load_agent
                path = {'original':BASELINE/'step_100000.zip',
                        'edge':EDGE/'step_100000.zip'}.get(use_ppo, COMBO/'latest.zip')
                if not path.exists():
                    raise ValueError('Wait for the first combo checkpoint at 5,000 steps.')
                attach(t,load_agent(path))
            t.frame = self.frame
            self.last_sim,self.last_wall = 0,time.monotonic()
            outcome = t.run(frozen_weights() if use_ppo or isinstance(t,EdgeTrial) else load_weights())
            if isinstance(t,EdgeTrial):
                self.event_label.config(text='  >  '.join(t.events[-3:])[-68:])
            detail = f'   /   Peak {t.peak.max()*1000:.1f} mN   /   Worst centre error {t.worst.max()*1000:.2f} mm' if t.worst.any() else ''
            if isinstance(t,EdgeTrial) and t.absolute_mm is not None:
                detail=f'   /   Alignment {t.relative*1000:.2f} mm   /   Absolute {t.absolute_mm:.2f} mm   /   Retries {t.retries}'
            self.status.config(text=outcome.upper()+detail)
        except InterruptedError:
            self.status.config(text='Stopped')
        except Exception as e:
            self.status.config(text=str(e)[:92])
        finally:
            self.lock(False)

    def scan_replay(self,adaptive=True):
        if self.busy:
            return
        from robust import specification,write_suite
        from rebuild import BASE,verify_base,RebuildTrial
        from adaptive import MeasuredTrial
        try:
            seed=int(self.seed.get())
            if not 0<=seed<=999999999:
                raise ValueError('Use a seed between 0 and 999999999')
            case=self.scenario.get()
            if case=='classic':
                case='normal'
            spec=next((r for r in write_suite() if r['seed']==seed and r['case']==case),None)
            if spec is None:
                category='combined' if case in COMBOS else 'sensors' if case=='noise' else 'normal'
                spec=specification(seed,category,case=case)
            verify_base()
            if adaptive in ('motion','route'):
                from route import BASE as parent, RouteTrial
                from motion import MotionTrial
                latest=adaptive=='route'
                path=self.run_dir/'latest.zip' if latest else parent
                if not path.exists():
                    raise ValueError('Waiting for the first V8 checkpoint')
                self.event_label.config(text='V8 routing' if latest else 'V7 400k')
                self.run_robust(dict(spec=spec),path,RouteTrial if latest else MotionTrial)
                return
            self.event_label.config(text='Adaptive scan' if adaptive else 'V5 baseline')
            self.run_robust(dict(spec=spec),BASE,RebuildTrial if adaptive else MeasuredTrial)
        except Exception as exc:
            self.status.config(text=str(exc)[:95])

    def run_robust(self,row,path,scan_type=None):
        self.lock(True)
        original=self.m,self.scene,self.eye
        try:
            from route import failure_trial,RouteTrial,weights,BASE
            from motion import MotionTrial
            from ppo_play import attach,load_agent
            self.m=model()
            self.scene=mj.Renderer(self.m,480,640)
            self.eye=mj.Renderer(self.m,HEIGHT,WIDTH)
            if path is None:
                t=failure_trial(self.m,self.eye,row['failure'])
            else:
                baseline=path==BASE or (path.name=='best.zip' and dashboard.read(dashboard.RUN/'best.json').get('step')==0)
                t=(scan_type or (MotionTrial if baseline else RouteTrial))(self.m,self.eye,row['spec'])
                attach(t,load_agent(path))
            t.frame=self.frame
            self.last_sim,self.last_wall=0,time.monotonic()
            result=t.run(weights())
            if scan_type:
                mode='V8' if hasattr(t,'reroutes') else 'V7' if hasattr(t,'navigator') else 'V6' if hasattr(t,'memory') else 'V5'
                self.status.config(text=f"{mode}   {result.upper()}   /   {t.d.time:.1f} s total   /   {t.scan_count} scan stops   /   {t.scan_seconds:.1f} s scanning   /   Base travel {np.rad2deg(t.yaw_distance):.0f} deg")
                return
            self.status.config(text=f"Replay   {result.upper()}    /    Recorded   {row['outcome']}    /    Retries {t.retries}    /    Rejected readings {t.rejected}")
        except InterruptedError:
            self.status.config(text='Stopped')
        except Exception as exc:
            self.status.config(text=str(exc)[:95])
        finally:
            if self.scene is not original[1]:
                self.scene.close()
            if self.eye is not original[2]:
                self.eye.close()
            self.m,self.scene,self.eye=original
            self.lock(False)

    def train(self):
        if self.training:
            self.status.config(text='Pause PPO before changing the vision model.')
            return
        self.jobs = [['train.py'],['calibrate.py']]
        self.start()

    def test(self):
        self.jobs = [['policy.py','--seed',str(random.randrange(50000,900000)),'--count','100',
                      '--reference','--output','last_test.csv']]
        self.start()

    def start(self):
        self.lock(True)
        self.job = self.jobs.pop(0)
        self.log = ROOT/'studio.log'
        with self.log.open('w') as out:
            self.child = subprocess.Popen([sys.executable,'-u',*self.job],cwd=ROOT,stdout=out,stderr=out)
        self.poll()

    def poll(self):
        lines = self.log.read_text(errors='replace').splitlines()
        status = self.child.poll()
        self.status.config(text=self.job[0]+'    /    '+(lines[-1][:80] if lines else 'Starting'))
        if self.job[0]=='policy.py':
            self.plot(ROOT/'last_test.csv')
        if status is None:
            self.root.after(300,self.poll)
            return
        self.child = None
        if self.cancel:
            self.status.config(text='Stopped')
        elif status == 0 and self.jobs:
            self.start()
            return
        elif status==0 and self.job[0]=='calibrate.py':
            self.refresh()
            self.status.config(text='Training complete. Run Test 100 to evaluate the new model.')
        self.lock(False)

    def stop(self):
        self.cancel = True
        if self.child and self.child.poll() is None:
            self.child.terminate()

    def close(self):
        if self.busy:
            self.stop()
            self.root.after(350,self.close)
            return
        self.scene.close()
        self.eye.close()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    studio = Studio(root)
    root.mainloop()
