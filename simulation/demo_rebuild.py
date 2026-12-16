"""Replay a seeded MuJoCo knockdown. Ground truth is used only for the replay checks."""
import json
from rebuild import RUN,BASE,verify_base,RebuildTrial,weights
from robust import write_suite

SEED=7000901


def render():
    import mujoco as mj
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from sensors import model,HEIGHT,WIDTH
    from ppo_play import load_agent,attach
    verify_base()
    spec=next(s for s in write_suite() if s['seed']==SEED)
    m=model()
    cam=mj.MjvCamera()
    cam.lookat[:]=[.092,0,.107]
    cam.distance=.47
    cam.azimuth=152
    cam.elevation=-23
    font=ImageFont.truetype('segoeuib.ttf',17)
    small=ImageFont.truetype('segoeui.ttf',15)
    frames=[]
    delays=[]
    state={'next':0,'fall':None,'before':None,'floor':None}
    with mj.Renderer(m,HEIGHT,WIDTH) as eye,mj.Renderer(m,384,576) as scene:
        t=RebuildTrial(m,eye,spec)
        attach(t,load_agent(BASE))
        def capture(trial,final=False):
            now=t.d.time
            # Verify the actual height of the blue cube, which is second in this replay.
            z=t.d.xpos[-1,2]*1000
            if 'fallen' not in t.injected:
                if len(t.order)==1 and t.active_cube==2 and t.phase=='Gentle placement' and 57<z<64:
                    state['before']=float(z)
                if state['before'] is None:
                    return
            elif state['fall'] is None:
                state['fall']=now
                state['next']=0
            delta=now-state['fall'] if state['fall'] else -1
            if delta>.5 and z<24 and state['floor'] is None:
                state['floor']=float(z)
            if not final and now<state['next']:
                return
            delay=70
            interval=.34
            if final:
                label=f'Stable for 5 s   /   {t.relative*1000:.2f} mm alignment error'
                delay=2500
            elif delta<0:
                label='Two cubes stacked'
                interval=.18
            elif delta<.85:
                label='Test disturbance knocks blue off the base'
                interval=.045
                delay=130
            elif not t.rebuilding:
                label='Blue has fallen   /   Red base remains'
                delay=180
            elif t.pulls:
                label='Replace blue on the rebuilt tower' if t.phase!='Scoring tower' else 'Checking stability'
            elif len(t.order)==2 and t.order[-1]==1:
                label='Retrieve blue from the edge of the workspace'
            elif t.events[-1]=='Pick green' or t.phase=='Gentle placement':
                label='Rebuild on red with the green cube'
            else:
                label='Recheck the base and locate displaced cubes'
                interval=.65
            scene.update_scene(t.d,camera=cam)
            im=Image.new('RGB',(576,458),'#101721')
            im.paste(Image.fromarray(scene.render()),(0,32))
            draw=ImageDraw.Draw(im)
            draw.text((14,5),'V6    /    FALLEN TOWER RECOVERY',font=small,fill='#a5c7e5')
            draw.text((562,5),f'Simulation   {now:.1f} s',font=small,anchor='ra',fill='white')
            draw.text((14,425),label,font=font,fill='#ffc270' if 0<=delta<.85 else '#54ddbc')
            state['next']=now+interval
            if delta<0 or final or (.55<delta<.8):
                im.save(RUN/('before.png' if delta<0 else 'after.png' if final else 'fallen.png'))
            frames.append(im.quantize(colors=192,method=Image.Quantize.FASTOCTREE))
            delays.append(delay)
        t.frame=capture
        result=t.run(weights())
        print(result,state,t.d.xpos[-3:],t.events,flush=True)
        assert result=='pass' and state['before'] and state['floor'] and t.d.xpos[-1,2]>.095
        capture(t,True)
        frames[0].save(RUN/'rebuild.gif',save_all=True,append_images=frames[1:],duration=delays,loop=0,optimize=False)
        (RUN/'replay.json').write_text(json.dumps(dict(seed=SEED,model=verify_base(),outcome=result,
            before_mm=state['before'],fallen_mm=state['floor'],final_mm=float(t.d.xpos[-1,2]*1000),
            alignment_mm=t.relative*1000,seconds=t.d.time,events=t.events),indent=2))


def show():
    from studio import Studio,tk
    root=tk.Tk()
    app=Studio(root)
    root.title('LeArm AI   /   Adaptive recovery   /   Missed grip and fallen tower')
    app.scenario.set('fallen+miss')
    app.seed.set(str(SEED))
    app.speed.set(5)
    app.preview()
    original=app.frame
    def frame(t):
        if 'fallen' in getattr(t,'injected',set()) and not getattr(t,'rebuilding',False):
            if not hasattr(t,'prior_speed'):
                t.prior_speed=app.speed.get()
                app.speed.set(1)
        elif hasattr(t,'prior_speed'):
            app.speed.set(t.prior_speed)
            del t.prior_speed
        original(t)
    app.frame=frame
    def play():
        app.scan_replay()
        print(app.status['text'],flush=True)
    root.lift()
    root.after(650,play)
    root.mainloop()


if __name__=='__main__':
    import sys
    render() if '--render' in sys.argv else show()
