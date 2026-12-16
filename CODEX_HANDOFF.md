# Codex handoff for the home PC

## Current state

Use branch **master**. The GitHub repository originally had only main. This branch starts at 6ec7177 and includes the simulation work that previously existed only on the development PC. The remote default branch was left unchanged.

A V8 production run is active on the development PC with a target of **500,000 additional PPO steps**. It started from V7 step 400,000, including the optimiser and value function. The new step counter starts at zero. An initial 15k pilot was set aside after a failed retry test. The production run includes the fix and starts afresh from V7. Check the local status file for live progress. Git contains a verified **100,000-step snapshot**, not a live connection to the running trainer. Later saves on either PC stay local. If a newer snapshot is available from the development PC, prefer it over a fork from 100k. Do not merge the histories of independently resumed PPO runs.

## Home setup

On an existing checkout, preserve any local work, fetch origin and switch to master. For a new Windows checkout use PowerShell with Python 3.12.

    git clone --branch master https://github.com/Noflashed/Le-Arm-Stacking.git
    Set-Location Le-Arm-Stacking
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r simulation/requirements.txt

The simulator needs the 31 generated STL files. Copy the existing simulation/meshes directory from the development PC, or get the [official Rhino drawing](https://drive.google.com/file/d/1nnS4vcl5M0Qn77ZzuI08aDC74bWVfbex/view), save it as simulation/LeArm.3dm and run the following command. The drawing and extracted meshes are excluded from Git.

    .\.venv\Scripts\python.exe simulation/extract.py

For a fresh home checkout restore the included checkpoint before training.

    .\.venv\Scripts\python.exe simulation/handoff.py
    .\.venv\Scripts\python.exe -m unittest discover -s simulation

Restore verifies the saved hashes and refuses to overwrite existing V8 training, failure or evaluation data. It restores PPO parameters, optimiser, counts, completed episodes and failure replays. A new episode starts on resume. The simulator and random sequence do not resume mid-episode.

Open **LeArm Training Studio.cmd**. Compare **V8 latest**, **V7 400k** and **V6 adaptive** with identical seeds and scenarios. **Train V8** continues from the local checkpoint to 500,000 total V8 steps. **Pause PPO** stops at a rollout boundary. **Reliability dashboard** shows evaluation workers, failure replays and checkpoint selection. **Resume evaluations** starts any missing evaluators. Closing the window leaves the background processes running.

For command line operation use separate terminals in the repository root. Do not start duplicate workers if Studio has already started them.

    .\.venv\Scripts\python.exe simulation/ppo_train.py --route --steps 500000
    .\.venv\Scripts\python.exe simulation/reliability.py baseline --route
    .\.venv\Scripts\python.exe simulation/reliability.py select --route

## Controller and baselines

* simulation/v8/baselines/original.zip is the frozen original winner used for fine grip and placement. The runtime copy in simulation/v7/baselines/v6/best.zip has the same hash. Keep both.
* simulation/v8/baselines/v7_400k.zip is the motion policy used to initialise V8 and compare on the V7 controller. Both hashes are in simulation/v8/baselines/sha256.json.
* simulation/route.py uses the V7 network dimensions. Transit decisions remain active. Two additional decision contexts use observation slots 9 and 10 for safe pickup ranking and approach, withdrawal and waypoint choices. These are new meanings for the existing three outputs. The policy ranks only grasps cleared by the existing planner. Miss recovery takes priority.
* V8 pairs a recent moving-camera detection with a settled image if position and rotation agree. Missing or inconsistent observations fall back to stationary checks. After a missed grip V8 restores the full stationary scan protocol. Repeated inspection at the same pose skips unnecessary movement. Tower height and top-face checks remain.
* The planner shortens turns, moves inward during carriage and adjusts approach and retreat heights within the reach envelope. Final contact, release, foam load penalties and the five-second hold are unchanged. The simulation uses an assumed 60 mm riser and nominal 40 mm foam cubes.

## First validation at 100k

Both policies passed 31/36. The 30 joint successes averaged 56.82 s with V7 and 53.37 s with V8, a 6.1% reduction. Mean alignment error rose from 1.108 to 1.164 mm. Mean peak placement load rose from 52.24 to 53.53 mN, so the load gate retained V7. The V8 controller recovered seed 6000031 but missed a cube on 6000012. Inspect those two next. These numbers include controller changes and PPO learning. Raw matched data and summaries are in simulation/v8/reports. Their model digests match the frozen V7 policy and the handoff checkpoint.

## What to verify next

1. Inspect simulation/v8/training/status.json, trainer.log, history.jsonl and the evaluation logs. The 36-case V7 control passed 31 with 57.39 s mean time, 1.096 mm mean alignment error and 51.81 mN mean peak support load on successes. The original control and V7 full benchmark summaries are under simulation/v7/evaluation. Their success counts were 847 and 843 out of 1,000 respectively.
2. At every 100k, compare passes across the 36 cases and compare duration, alignment and peak force only on the shared successes. Validation step zero runs the V7 controller. Each V8 candidate uses the new planner. Monitor paired load, worst load, collisions and misses. The selector retains V7 when V8 fails the motion gates. The selected model then runs the same 1,000 cases unless the baseline is reused. These scenes have informed development, so reserve fresh seeds for independent evaluation.
3. Recheck normal seed 7000002, moving+miss+noise seed 7000957, fallen+miss seed 7000901 and cluster seed 7000170. The missed-grip case was close to the 3 mm tolerance even after the fix. One Studio comparison at V8 20k took 48.5 s versus 52.0 s at V7 400k on seed 7000002. This is a single example.
4. The staged simulation passed 47 tests with the local meshes. The snapshot restored on a clean test copy and continued to 101k. No firmware upload, physical calibration or robot motion was performed. See [CALIBRATION.md](CALIBRATION.md) before any real hardware work. The stationary CubeProbe telemetry depends on the vendor headers and has not been compiled on this PC.
