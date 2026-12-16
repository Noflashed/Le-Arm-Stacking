"""Estimate the systematic placement drift from completed training rollouts."""
import numpy as np
import mujoco as mj
from policy import Trial, load_weights
from sensors import model, HEIGHT, WIDTH, ROOT

def calibrate():
    m = model()
    weights = load_weights(calibrated=False)
    offsets = []
    with mj.Renderer(m, HEIGHT, WIDTH) as renderer:
        for seed in range(6000,6016):
            trial = Trial(m,renderer,seed)
            outcome = trial.run(weights)
            print(seed,outcome,flush=True)
            if outcome == 'pass':
                offsets.append(trial.d.xpos[-3:,0]-trial.targets[:,0])
    if len(offsets) < 8:
        raise RuntimeError("Too few complete trials to estimate drift")
    correction = np.median(offsets,axis=0)
    print('Radial compensation in mm',correction*1000)
    np.save(ROOT/'release.npy',correction)


if __name__ == '__main__':
    calibrate()
