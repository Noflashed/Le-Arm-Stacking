# V4 reliability training

Launch **LeArm Training Studio.cmd** from the project folder. Reopen Studio if an older copy is still open. The main bar tracks the extra 500,000 PPO steps starting from the frozen combined-fault checkpoint. **Pause PPO** saves at a rollout boundary. **Train V4** resumes the saved run. Closing Studio leaves the workers running. **Watch PPO.cmd** demonstrates a recent training layout with the latest checkpoint while the metrics update.

## Reliability dashboard

* Compare the baseline and selected model on the same 1,000 layouts. Counts update every five cases. A dash means pending or no successful stack. Reopen the dashboard after playback. **Resume evaluations** starts missing workers after an interruption. Keep the computer awake for background work.
* Select a training failure to replay its recorded actions or try the same scene with the baseline, latest or validation leader. The wrist preview and sonar label are independent visual aids. They do not show the exact delayed or dropped samples the controller received.
* **Prioritise training failures** changes the live curriculum on subsequent resets. By default each shuffled group of 20 draws includes six random scenarios, five repeats of failed scenes with fresh policy actions, four variations, three combined cases and two normal cases. With priority enabled, 80% of draws are redirected to repeats or variations. Missing examples fall back to fresh scenes.
* The earlier **Run combos**, **Run edge**, **Replay original 100k** and **Compare cases** use the previous controllers. Existing weights are also copied under v4/baselines with a SHA-256 manifest.

## Evaluation protocol

Training seeds are in [3000000,5000000). At 0, 100k, 200k, 300k, 400k and 500k additional steps the selector compares 36 fixed validation cases starting at 6000000, four per category with equal numbers of gap and virtual-force trials. The score is passes plus deliberate instability stops minus twice the collision count. Ties favour more passes, then smaller mean alignment error and lower mean peak load on successful stacks. Exact ties retain the earlier policy. This small selection sample can miss regressions.

The independent benchmark in v4/benchmark.jsonl starts at seed 7000000 and has 150 normal, 150 clustered, and 100 each for access, fallen towers, grip, sensor, mechanics, foam and combined conditions. Both runs use the V4 simulation and controller. Baseline uses the saved combined policy. After validation, the winner runs the benchmark once. If the baseline wins, its results are reused. No benchmark cases are fed into the replay curriculum. Stops are reported separately from successful stacks. Cases outside the inverse kinematics workspace count as failures.

Progress and outcome breakdowns are under v4/evaluation. JSONL files store individual results with model and suite hashes. Training failures store the sampled specification, seed, event trace, metrics and action array under v4/failures. History, TensorBoard data and checkpoints are under v4/training. Latest saves every 5k steps and archives every 25k. v4/best.json and best.zip refer to the validation leader, with step 0 denoting the frozen baseline.

## Simulation limits

PPO adjusts small radial, tangential, roll and finger-gap corrections. Detection, scanning, grasp sequencing, recovery and support checks use the existing vision and scripted controller. Failures before control starts consume one terminal placeholder step. More PPO steps alone cannot fix missed detections.

Stress trials vary cube mass (1-10 g), edge (38-42 mm), friction and contact softness around the nominal 40 mm foam task. Contact compliance approximates foam. It does not model permanent deformation. Other trials vary brightness, mounting error, missing readings, sonar delay, joint offsets, backlash, flex and speed. The no-force mode masks finger force observations, verifies jaw spacing and uses estimated release height. Simulated loads remain available for evaluation. Jaw position availability, compliance, reach and camera and ultrasonic calibration still need real hardware checks. No hardware commands are issued.
