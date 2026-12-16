# Adaptive wrist scanning

Open **Watch adaptive scans.cmd** for the three demo scenes. **Adaptive scan** and **V5 baseline** in Training Studio use the same frozen weights, seed and scenario. For known benchmark seeds select the matching scenario to reproduce all perturbations. Use normal for the standard three-cube demo, seed 7000002. **Run stack** and the reliability dashboard retain their previous behaviour.

The wrist camera samples during open-gripper travel. Moving views guide the search. The arm checks remembered locations with two stationary detections before using them. A failed grip prioritises the missed cube. After pulling a fallen cube closer, the scanner checks the pull direction first. A missing detection expands the search. A complete set of verified colours ends it immediately.

Run compare_scans.py with the project Python environment from simulation to repeat 24 paired trials. The results in adaptive_run/pairs.jsonl include simulated seconds, scan stops, time in the search routine and cumulative absolute base rotation in radians. The comparison is exploratory and includes development examples. Run demo_adaptive.py --render to recreate the synchronised animations.

AdaptiveEnv adds a bounded cost for elapsed time and base rotation for future PPO experiments. The demonstrations use the unchanged V5 winner. The controller is experimental and has not been calibrated on hardware.
