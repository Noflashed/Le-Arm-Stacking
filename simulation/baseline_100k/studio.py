"""Local desktop controls for simulated stacking, training and regression runs."""
import json
import random
import subprocess
import sys
import time
import tkinter as tk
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
        self.seed = tk.StringVar(value='51091')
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
                         ('Train vision',self.train),('Test 100',self.test),('Stop',self.stop)]:
            btn = tk.Button(controls,text=name,command=cmd,relief='flat',bg=ACCENT if name=='Run stack' else PANEL,
                            fg=BG if name=='Run stack' else TEXT,font=('Segoe UI',11),padx=14,pady=5)
            btn.pack(side='left',padx=4)
            self.buttons.append(btn)
        tk.Scale(controls,variable=self.speed,from_=1,to=6,orient='horizontal',bg=BG,fg=TEXT,
                 highlightthickness=0,troughcolor=PANEL,length=100).pack(side='left')
        label(controls,'x speed',10,MUTED).pack(side='left')
        label(body,'Three 40 mm foam cubes   /   Simulated camera mount and sonar   /   No hardware connection',10,MUTED).grid(row=4,column=0,columnspan=2,sticky='w')
        self.run_dir = ROOT/'ppo_run'
        self.run_dir.mkdir(exist_ok=True)
        self.ppo_process = None
        bar = tk.Frame(body,bg=PANEL,padx=6,pady=5)
        bar.grid(row=5,column=0,columnspan=2,sticky="ew",pady=(8,0))
        self.ppo_label = label(bar,'PPO',10,ACCENT)
        self.ppo_label.pack(fill="x")
        self.progress = tk.Canvas(bar,bg=BG,height=5,highlightthickness=0)
        self.progress.pack(fill="x",pady=5)
        for title,cmd in [('Start / resume PPO',self.start_ppo),('Pause PPO',self.pause_ppo),
                          ('Run PPO',lambda:self.run(True)),('Compare 12',self.compare)]:
            tk.Button(bar,text=title,command=cmd,bg=BG,fg=TEXT,relief='flat',
                      padx=10,font=('Segoe UI',10)).pack(side='left',padx=3)
        self.curve = tk.Canvas(bar,width=300,height=32,highlightthickness=0,bg=BG)
        self.curve.pack(side='right')
        self.refresh()
        self.preview()
        self.poll_ppo()
        root.protocol('WM_DELETE_WINDOW',self.close)

    def refresh(self):
        stats = json.loads((ROOT/'grasp.json').read_text())
        self.metrics.config(text=f"Validation XY     {stats['raw_mean_xy_mm']:.3f}  to  {stats['trained_mean_xy_mm']:.3f} mm")
        self.plot(ROOT/'cad_trials.csv')

    def plot(self,path):
        rows = path.read_text().splitlines()[1:] if path.exists() else []
        self.graph.delete('all')
        wins = 0
        for i,row in enumerate(rows):
            good = ',pass,' in row
            wins += good
            self.graph.create_rectangle(3+2.92*i,30,5+2.92*i,56,fill=ACCENT if good else '#ff8465',outline='')
        self.graph.create_text(2,12,anchor='w',text=f"Stack trials     {wins} / {len(rows)} passed",fill=TEXT,font=('Segoe UI',10))

    def trial(self):
        seed = int(self.seed.get())
        if not 0 <= seed <= 999999999:
            raise ValueError('Use a seed between 0 and 999999999')
        trial = Trial(self.m,self.eye,seed)
        trial.reference = True
        trial.gentle = True
        return trial

    def preview(self):
        trial = self.trial()
        self.draw(trial)
        r = np.linalg.norm(trial.d.xpos[-3:,:2],axis=1)*1000
        self.status.config(text=f'Pickup radii    /    Red {r[0]:.0f} mm     Green {r[1]:.0f} mm     Blue {r[2]:.0f} mm')

    def randomise(self):
        self.seed.set(str(random.randrange(40000,1000000)))
        self.preview()

    def picture(self,widget,frame):
        widget.photo = ImageTk.PhotoImage(Image.fromarray(frame))
        widget.config(image=widget.photo)

    def draw(self,t):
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

    def frame(self,t):
        self.draw(t)
        self.root.update()
        if self.cancel:
            raise InterruptedError
        delay = (t.d.time-self.last_sim)/self.speed.get()
        time.sleep(max(0,self.last_wall+delay-time.monotonic()))
        self.last_sim,self.last_wall = t.d.time,time.monotonic()

    def lock(self,busy):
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
            step,total = data.get('step',0),data.get('total',100000)
            title = (f"PPO   {state.upper()}      {step:,} / {total:,} steps      "
                     f"{data.get('wins',0)} / {data.get('episodes',0)} episodes passed      "
                     f"Reward (10) {data.get('mean_reward',0):.2f}      Saved {data.get('saved',0):,}")
            self.ppo_label.config(text=title)
            self.progress.delete('all')
            self.progress.create_rectangle(0,0,self.progress.winfo_width()*step/total,5,fill=ACCENT,width=0)
            history = self.run_dir/'episodes.csv'
            if history.exists():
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
        target = 100000
        if state.exists():
            data = json.loads(state.read_text())
            target = data['total'] + (100000 if data['state']=='complete' else 0)
        with (self.run_dir/'trainer.log').open('w') as out:
            self.ppo_process = subprocess.Popen([sys.executable,'-u','ppo_train.py','--steps',str(target)],
                  cwd=ROOT,stdout=out,stderr=out,creationflags=subprocess.CREATE_NO_WINDOW)
        self.training = True
        self.status.config(text='PPO training in background. Closing Studio leaves it running.')

    def pause_ppo(self):
        if self.training:
            (self.run_dir/'pause').touch()
            self.status.config(text='Pause requested. Saving after the current 1,000-step rollout.')

    def compare(self):
        if not self.busy and (self.run_dir/'latest.zip').exists():
            self.jobs = [['ppo_play.py','--seed',self.seed.get(),'--count','12']]
            self.start()

    def run(self,use_ppo=False):
        if self.busy:
            return
        self.lock(True)
        try:
            t = self.trial()
            if use_ppo:
                from ppo_play import attach,load_agent
                attach(t,load_agent())
            t.frame = self.frame
            self.last_sim,self.last_wall = 0,time.monotonic()
            outcome = t.run(load_weights())
            detail = f'   /   Peak {t.peak.max()*1000:.1f} mN   /   Worst centre error {t.worst.max()*1000:.2f} mm' if t.worst.any() else ''
            self.status.config(text=outcome.upper()+detail)
        except InterruptedError:
            self.status.config(text='Stopped')
        except Exception as e:
            self.status.config(text=str(e)[:92])
        finally:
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
