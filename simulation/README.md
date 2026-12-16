# LeArm AI three-cube training lab

[Current V8 routing, checkpoints and home setup](../CODEX_HANDOFF.md)

[V7 motion control, training and checkpoint comparison](MOTION.md)

[V5 sensor recovery, revised reward and live PPO training](RECOVERY.md)

[Previous V4 reliability dashboard, training and 1,000-case benchmark](RELIABILITY.md)

[Combined recovery training and Studio controls](COMBOS.md) · [Physical calibration](../CALIBRATION.md)

[Current edge-case Studio controls and benchmark](EDGE.md). The earlier classic workflow is documented below.

[PPO training and replay controls](PPO.md)

Run **LeArm Training Studio.cmd** in the project root. Choose **Randomise** and **Run stack**. Replay a specific layout by entering its seed. The second panel shows live wrist RGB, ultrasound and detected colours. The status bar reports peak simulated support load and the measured XY displacement from the original target. **Test 100** evaluates fresh seeds. **Train vision** replaces the local network and recalibrates placement. The initial chart shows the saved benchmark, not a new evaluation after retraining.

[Watch the accelerated replay](three-cubes.gif) or run replay.py to render seed 51091 again.

## Reproduce on Windows

Use the virtual environment and CAD extraction instructions in the [project README](../README.md). All commands run from the project root. The supplied model can run without retraining once the meshes are extracted.

    .\.venv\Scripts\python simulation/train.py
    .\.venv\Scripts\python simulation/calibrate.py
    .\.venv\Scripts\python simulation/policy.py --view --reference --seed 51091
    .\.venv\Scripts\python simulation/policy.py --reference --seed 51091 --count 100 --output simulation/last_test.csv
    .\.venv\Scripts\python simulation/policy.py --reference --grams 3 --softness 12 --seed 51091
    .\.venv\Scripts\python simulation/pressure_test.py --shift --fixed
    .\.venv\Scripts\python simulation/pressure_test.py --shift
    .\.venv\Scripts\python -m unittest discover -s simulation

## What learns

The camera uses Rhino objects 907 through 1201, including the bracket, housing, lens and screen. Re-run extract.py if upgrading from the old model. Lens 915 is centred near CAD (253.909, 4.567, 269.809) mm. Relative to the wrist axis intersection from objects 1573 and 1587 this is (-40.170, 0.862, 51.194) mm in the simulation pitch frame. The lens points along CAD -Y. The bracket screws attach to the pitch housing, so rotating the fingers does not rotate the camera. The optical centre is approximated by the lens mesh centre. The camera meshes are visual only.

OpenCV extracts colour contours from 22 rendered 320 x 240 wrist views at two distances. An additional sweep checks missed colours. A nine-ray range approximation with 1 mm Gaussian noise prioritises plausible detections. The arm can still detect a cube when the beam misses it. A 52 mm yellow target with a known location lets the reference scan correct one component of the assumed camera translation. The ultrasonic mount, 56 degree vertical field of view and image orientation still need physical calibration.

PyTorch trains a 6-32-32-2 network on 400 procedurally generated layouts. It predicts XY corrections from apparent centre offset, square orientation and two dimensions. Training uses simulator positions for labels. Validation uses another 40 layouts. See grasp.json for errors on detected examples only. Model weights in grasp.npz run through NumPy. The raw rectangle angle is retained. The median radial landing error at each layer from 16 separate fixed-release trials becomes release.npy. This is supervised learning plus calibration. Scanning, red-green-blue ordering, inverse kinematics and touch control are programmed. No PPO training or physical data was used.

## Contact control

The simulated arm sits on a 60 mm riser. Pickup centres span 120 to 184 mm from the axis within +/-1.53 radians. A layout-specific minimum separation is sampled between 68 and 95 mm. The target requires 74 mm clearance between centres. Each cube samples a full turn of yaw independently. Square faces repeat every 90 degrees. The grip height is 24 mm above the cube base for flange clearance. The approach height decreases near full extension. The target is 129 mm from the axis. Cube yaw and lighting vary. The scene excludes touching or hidden cubes. The pickup list is scanned before the sequence. The controller remeasures the support before each subsequent pickup and assumes it stays put during transfer.

The nominal 40 mm, 3 g cubes use compliant rigid-body contacts. The softness option is the MuJoCo contact time constant in milliseconds, not measured foam stiffness. There is no permanent deformation or foam recovery model. The gripper commands a 39.5 mm gap. Both simulated finger actuators must indicate resistance after lifting. A closer wrist view estimates the top face centre, while a median of nine range samples estimates its height. A missing face, lateral shift over 5 mm or height discrepancy over 2.5 mm stops the trial. The final 7 mm descent uses a smooth ramp over up to 2.65 s. It stops at 8 mN measured normal load, then opens over 0.55 s. The threshold is not a peak-force ceiling. The supporting cube takes the weight as the fingers release. This is force, not pressure per unit area.

All contact loads use MuJoCo feedback. Identifying the support contact pair is privileged simulation information. A physical implementation needs a validated contact or force signal. Neither camera nor ultrasound measures that force. Camera calibration, real servo limits, grip force, cube mass, compression and friction must be measured before transfer. The stock base cannot execute this vertical path as modelled. No ESP32 firmware changes or hardware commands are included.

## CAD-camera benchmark

[100 new layouts](cad_trials.csv) from seeds 51000 through 51099 passed with the trained corrections, reference scan and gentle placement. The average worst centre error was 0.99 mm and the maximum was 1.784 mm. Run policy.py with --reference --seed 51000 --count 100 to repeat. Seed 51091 starts with red at 182 mm, green at 121 mm and blue at 161 mm. The CAD simulation still assumes the raised base and idealised proprioception.

## Historical experiments with the previous camera and narrower layouts

For seeds 30000 through 30099 each cube centre must stay within 3 mm of its absolute target for the final five seconds, with no detected arm collisions or arm support. The original fixed-height controller with --fixed --raw passed 100/100, as did --fixed with learned corrections. Mean worst error fell from 1.47 to 0.85 mm. The --fixed --mount-mm 3 stress test passed 49/100. Adding --reference restored 100/100 in the same model. See raw.csv, trained.csv, stress.csv and reference.csv. The gentle routine with --reference also passed 100/100 in adaptive.csv before a subsequent grip-check change for softer foam. The original eight regression tests include a blind camera, an offset camera and a shifted stack.

The paired pressure tests use seeds 40000 through 40019. The test harness translates the settled substack 1.8 mm in a random direction after the first placement and 0.8 mm back after the second. These perturbations never enter the controller as coordinates. Both variants passed 20/20. Mean peak normal force during final approach and release fell from 78.19 to 37.20 mN. Mean worst horizontal centre mismatch between successive layers fell from 1.89 to 0.42 mm. The support_motion_mm field measures net movement of lower cubes after the test shift and placement. See fixed_shift.csv and gentle_shift.csv. These results describe the specified simulated conditions only.
