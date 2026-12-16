"""Render a reproducible side-by-side replay from live physics and RGB observations."""
import cv2
import numpy as np
from PIL import Image
import mujoco as mj
from sensors import ROOT, model, sonar, HEIGHT, WIDTH
from policy import Trial, load_weights


def replay(seed=51091,case=None):
    m = model()
    cam = mj.MjvCamera()
    cam.lookat[:] = [.02,0,.155]
    cam.distance,cam.azimuth,cam.elevation = .68,130,-23
    frames = []
    rng = np.random.default_rng(7)
    with mj.Renderer(m,HEIGHT,WIDTH) as eye, mj.Renderer(m,400,480) as scene:
        if case:
            from edge import EdgeTrial, EDGE, COMBO, frozen_weights
            from ppo_play import attach,load_agent
            trial=EdgeTrial(m,eye,seed,case)
            attach(trial,load_agent(COMBO/'latest.zip' if '+' in case else EDGE/'step_100000.zip'))
        else:
            trial = Trial(m,eye,seed)
        trial.reference = True
        trial.gentle = True
        def capture(t):
            if frames and t.d.time < frames[-1][0] + .145:
                return
            scene.update_scene(t.d,camera=cam)
            eye.update_scene(t.d,camera='wrist')
            rgb = np.full((400,820,3),[16,23,33],np.uint8)
            rgb[:,:480] = scene.render()
            rgb[50:290,490:810] = eye.render()
            echo = sonar(m,t.d,rng)
            for y,txt in [(31,'WRIST CAMERA'),(323,f'Ultrasonic   {echo*1000:.0f} mm'),
                          (353,'Found   '+'   '.join(('R','G','B')[i] for i in sorted(t.found))),
                          (384,t.phase.replace('Checking camera against yellow target','Checking reference'))]:
                cv2.putText(rgb,txt,(497,y),cv2.FONT_HERSHEY_SIMPLEX,.58,(102,230,201),1,cv2.LINE_AA)
            frames.append((t.d.time, Image.fromarray(rgb).quantize(128)))
        trial.frame = capture
        outcome = trial.run(frozen_weights() if case else load_weights())
        print(seed,outcome,trial.worst*1000)
    images = [im for _,im in frames]
    images[0].save(ROOT/(f'{case}.gif' if case else 'three-cubes.gif'),save_all=True,append_images=images[1:],
                   duration=60,loop=0)


if __name__ == '__main__':
    import argparse
    from scenarios import CASES,COMBOS
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=CASES+COMBOS)
    parser.add_argument('--seed',type=int,default=51091)
    args=parser.parse_args()
    replay(args.seed,args.case)
