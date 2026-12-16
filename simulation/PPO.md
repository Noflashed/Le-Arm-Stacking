# PPO controls

[Current edge-case Studio controls and benchmark](EDGE.md). The earlier classic workflow is documented below.

Open **LeArm Training Studio.cmd**. The lower panel tracks the actual CPU trainer, its most recent save and episode rewards. The camera and robot panes show a separate simulation when you click **Run PPO**. That button loads the latest complete checkpoint for the chosen seed. **Run stack** uses the same scripted controller without PPO. **Compare 12** runs both on twelve identical layouts starting at the displayed seed and saves per-trial metrics under ppo_run.

**Start / resume PPO** trains towards 100,000 decisions, resumes an incomplete run, or adds another 100,000 if the previous target was reached. **Pause PPO** saves at the next 1,000-step rollout boundary. Closing Studio leaves training running. The Stop button controls replay and foreground experiments. **Train vision** is the earlier supervised procedure and replaces the perception model used by both controllers.

From the project root with the dependencies in simulation/requirements.txt installed, use

    .\.venv\Scripts\python simulation/ppo_train.py --steps 100000
    .\.venv\Scripts\python simulation/ppo_play.py --seed 750000 --count 12
    .\.venv\Scripts\tensorboard --logdir simulation/ppo_run/tensorboard

The learner saves latest.zip every 5,000 steps and numbered archives every 25,000. A resume restores policy and optimizer at the saved step and starts a new physical episode. It does not restore the partially completed stack. The CSV records completed episodes only. Checkpoint files are local Stable-Baselines3 models. Only load trusted models.

## What a step means

Each Gymnasium step updates a smoothed residual action for up to 25 milliseconds of simulated motion. Each episode starts with a wrist scan and the existing RGB pose network. The controller still chooses the red, green, blue order, performs inverse kinematics and checks support height and contact. The 33 observations include motion phase, layer, measured pickup and support poses, joint positions, simulated finger forces, range and current corrections. PPO can trim radial and tangential motion by up to 1.5 mm, wrist roll by 3 degrees and half-gap by 0.08 mm. Scanning, most transit and the five-second stability check advance outside the policy steps.

The reward favours alignment, lift, accurate placement and a stable final tower. It penalises large actions, excess contact force and collisions. Ground-truth positions are used for reward and evaluation. The existing gentle controller still depends on simulated force signals. The robot assumes a 60 mm riser and the previous foam contact model. Training is offline with no hardware connection.

Initial settings use a CPU MLP, 1,000 steps per rollout, minibatches of 100, five epochs and learning rate 0.0003. Training layouts use random seeds between 1,000,000 and 1,999,999 and a simulated wrist offset of up to 3 mm. Evaluate on separate seeds. The baseline already succeeds on many of these trials, so compare placement error and load in addition to success.
