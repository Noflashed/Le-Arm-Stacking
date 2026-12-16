"""Synchronised MuJoCo playback of V5 and adaptive scans."""
from adaptive import AdaptiveTrial,MeasuredTrial,OUT,BASE,verify_base,weights,write_suite


def render(seed):
    import mujoco as mj
    from PIL import Image,ImageDraw,ImageFont
    from sensors import model,HEIGHT,WIDTH
    from ppo_play import attach,load_agent
    verify_base()
    m=model()
    agent=load_agent(BASE)
    cam=mj.MjvCamera()
    cam.lookat[:]=[.046,0,.125]
    cam.distance=.62
    cam.azimuth=139
    cam.elevation=-25
    font=ImageFont.truetype('segoeuib.ttf',16)
    small=ImageFont.truetype('segoeui.ttf',14)
    spec=next(s for s in write_suite() if s['seed']==seed)
    clips=[]
    with mj.Renderer(m,288,384) as scene,mj.Renderer(m,HEIGHT,WIDTH) as eye:
        for cls,title,colour in [(MeasuredTrial,'V5 baseline','#c3d5f5'),(AdaptiveTrial,'Adaptive vision','#59ebc0')]:
            t=cls(m,eye,spec)
            attach(t,agent)
            clip=[]
            def capture(trial,final=False):
                if not final and trial.d.time<len(clip)*.4:
                    return
                scene.update_scene(trial.d,camera=cam)
                im=Image.new('RGB',(384,362),'#101721')
                im.paste(Image.fromarray(scene.render()),(0,38))
                draw=ImageDraw.Draw(im)
                draw.text((12,7),title,font=font,fill=colour)
                draw.text((370,7),f'{trial.scan_count} scan stops',anchor='ra',font=font,fill=colour)
                label=trial.phase if not final else result.upper()+'   /   '+f'{trial.relative*1000:.2f} mm alignment'
                draw.text((12,334),label,font=small,fill=colour if final else 'white')
                draw.text((370,334),f'{trial.d.time:.1f} s',anchor='ra',font=small,fill='white')
                clip.append(im)
            t.frame=capture
            result=t.run(weights())
            capture(t,True)
            clips.append(clip)
            print(seed,title,result,t.scan_count,t.d.time,flush=True)
    frames=[]
    for i in range(max(map(len,clips))):
        frame=Image.new('RGB',(772,362),'#304056')
        for j,clip in enumerate(clips):
            frame.paste(clip[min(i,len(clip)-1)],(388*j,0))
        frames.append(frame.quantize(colors=128,method=Image.Quantize.FASTOCTREE))
    frames[0].save(OUT/f'compare-{seed}.gif',save_all=True,append_images=frames[1:],
                   duration=[70]*(len(frames)-1)+[2400],loop=0,optimize=False)


def show():
    from studio import Studio,tk
    root=tk.Tk()
    app=Studio(root)
    app.speed.set(4)
    root.title('LeArm AI    /    Adaptive vision    /    Use V5 baseline to compare the same seed')
    def replay(seed):
        if app.busy:
            return
        spec=next(s for s in write_suite() if s['seed']==seed)
        app.seed.set(str(seed))
        app.scenario.set(spec['case'])
        app.scan_replay()
        print(seed,app.status['text'],flush=True)
    bar=tk.Frame(root,bg='#101721')
    bar.pack(fill='x',padx=20,pady=(0,8))
    for title,seed in [('Three cubes',7000002),('Moving support and missed grip',7000957),('Rebuild fallen tower',7000939)]:
        tk.Button(bar,text=title,command=lambda i=seed:replay(i),relief='flat',bg='#54ddbc',padx=14).pack(side='left',padx=4)
    root.lift()
    root.after(600,lambda:replay(7000002))
    root.mainloop()


if __name__=='__main__':
    import sys
    if '--render' in sys.argv:
        for seed in (7000002,7000957):
            render(seed)
    else:
        show()
