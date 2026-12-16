# V7 motion PPO

Reopen LeArm Training Studio.cmd to see V7. Choose a seed and scenario and use V7 latest and V6 adaptive to compare motion with the same initial conditions. Watch PPO.cmd uses the latest checkpoint on a recent training scene. The playback speed slider changes display timing only.

## What is trained

V6 step zero won validation. Its four-output policy stays frozen, including the original finger, roll and positioning corrections. V7 learns an additional three-output policy. Its actor and critic hidden layers and value head start with the winner's parameters. The 10 extra observation columns initially have zero weight. The motion head starts neutral and uses a new optimiser. The frozen policy at v7/baselines/v6/best.zip is required alongside a V7 policy for playback. Keep both files. Previous training folders and a V6 checkpoint snapshot remain intact.

The motion policy chooses a progression rate, inward path curvature and yaw timing every 25 physics ticks on eligible high moves. Commands are smoothed and taper to the same target. The rate multiplier is 0.75 to 1.25 when open and 0.90 to 1.10 when loaded. Inward displacement is limited to 6 mm open and 3 mm loaded. These are reference path controls, not measured joint speed limits. The original height, finger-gap and contact handling rules remain. Motion changes are disabled for descent, pickup contact, closing, opening, placement, low moves, raking and final scoring. Checks based on simulated placement loads do not certify physical foam compression.

V7 steps count motion-policy decisions, with a terminal placeholder for failures before the first decision. Counts are not directly comparable with V6 fine-control steps. The previous time and rotation penalties still apply. A bounded efficiency term rewards time saved relative to nominal transit and charges for command variation. The positive bonus fades above 45 mN and reaches zero at 100 mN of peak simulated placement load. This is reward shaping, not an enforced force cap. Full episode times in the evaluation logs measure actual stacking performance.

## Monitoring

The Studio dashboard reads v7/training/status.json and v7/evaluation. Independent workers validate the baseline and each 100k checkpoint on 36 matched cases, then run the winner on the same 1,000-case suite as the baseline. A checkpoint must maintain the pass and deliberate-stop counts, avoid increased collision count, and stay within 0.1 mm of mean baseline alignment on matched successes. Mean peak placement load on matched successes and maximum placement load across all cases cannot increase. Eligible policies are ranked by passes, collisions, paired time change and alignment. If step zero wins its benchmark is reused. No model is deployed.

Run from simulation using the project Python environment to resume the existing jobs.

    python ppo_train.py --motion --steps 500000
    python reliability.py baseline --motion
    python reliability.py select --motion
