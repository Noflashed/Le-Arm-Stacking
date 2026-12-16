"""Replay two V5 benchmark scenes with the frozen winning policy."""
import json
from recovery import RecoveryTrial, RUN, BASE, verify_base, weights
from robust import write_suite

EXAMPLES={7000957:'Noisy sensors and moving support',7000939:'Missed grip and fallen tower'}


def examples():
    digest=verify_base()
    rows={r['seed']:r for r in map(json.loads,(RUN/'evaluation/baseline.jsonl').read_text().splitlines())}
    specs={s['seed']:s for s in write_suite()}
    for seed,title in EXAMPLES.items():
        row=rows[seed]
        assert row['model']==digest
        yield title,dict(row,spec=specs[seed])


def render():
    import mujoco as mj
    from PIL import Image,ImageDraw,ImageFont
    from sensors import model,HEIGHT,WIDTH
    from ppo_play import attach,load_agent
    from robust_env import metrics
    m=model()
    agent=load_agent(BASE)
    cam=mj.MjvCamera()
    cam.lookat[:]=[.046,0,.125]
    cam.distance=.62
    cam.azimuth=139
    cam.elevation=-25
    font=ImageFont.truetype('segoeuib.ttf',16)
    with mj.Renderer(m,HEIGHT,WIDTH) as eye,mj.Renderer(m,360,480) as scene:
        for title,row in examples():
            trial=RecoveryTrial(m,eye,row['spec'])
            attach(trial,agent)
            frames=[]
            next_time=0
            def capture(t,final=False):
                nonlocal next_time
                if not final and t.d.time<next_time:
                    return
                slow=t.phase not in ('Scanning table','Checking tower','Scoring tower','Rescan missing colours','Search beyond pickup zone')
                next_time=t.d.time+(.36 if slow else 1.6)
                scene.update_scene(t.d,camera=cam)
                im=Image.new('RGB',(480,404),'#101721')
                im.paste(Image.fromarray(scene.render()),(0,0))
                draw=ImageDraw.Draw(im)
                label=t.phase
                if final:
                    label=f'{result.upper()}    /    {t.relative*1000:.2f} mm alignment error'
                draw.text((14,370),label,font=font,fill='#54ddbc')
                draw.text((464,370),f'{t.d.time:.1f} s',font=font,anchor='ra',fill='white')
                frames.append(im.quantize(colors=128,method=Image.Quantize.FASTOCTREE))
            trial.frame=capture
            result=trial.run(weights())
            print(row['seed'],result,trial.events,flush=True)
            actual=metrics(trial,result)
            assert all(row[k]==v for k,v in actual.items())
            capture(trial,True)
            frames[0].save(RUN/f"demo-{row['seed']}.gif",save_all=True,append_images=frames[1:],
                           duration=[90]*(len(frames)-1)+[2200],loop=0,optimize=False)
            print(len(frames),flush=True)


def show():
    from studio import Studio,tk
    root=tk.Tk()
    app=Studio(root)
    app.speed.set(5)
    cases=list(examples())
    root.title('LeArm AI    /    V5 benchmark replays')
    def play(i):
        if app.busy:
            return
        title,row=cases[i]
        root.title(f"V5    /    {title}    /    Seed {row['seed']}")
        app.seed.set(str(row['seed']))
        app.scenario.set(row['case'])
        app.event_label.config(text='V5    /    '+title)
        from adaptive import MeasuredTrial
        app.run_robust(row,BASE,MeasuredTrial)
        if app.status['text'].startswith('V5 '):
            print(app.status['text'],flush=True)
            if i==0 and auto.get():
                root.after(2400,lambda:play(1) if auto.get() else None)
    bar=tk.Frame(root,bg='#101721')
    bar.pack(fill='x',padx=20,pady=(0,8))
    auto=tk.BooleanVar(value=True)
    for i,(title,row) in enumerate(cases):
        tk.Button(bar,text=title,command=lambda i=i:play(i),relief='flat',bg='#54ddbc',padx=14).pack(side='left',padx=4)
    tk.Checkbutton(bar,text='Play both',variable=auto,bg='#101721',fg='white',selectcolor='#1c2938').pack(side='left')
    root.lift()
    root.after(700,lambda:play(0))
    root.mainloop()


if __name__=='__main__':
    import sys
    render() if '--render' in sys.argv else show()
