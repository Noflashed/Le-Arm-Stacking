# V5 recovery and PPO

Open LeArm Training Studio.cmd or Watch PPO.cmd from the project root. Reopen older windows to switch to V5. The reliability dashboard compares checkpoints against the frozen V4 winner running with V5 sensing and control. Existing V4 run data stays in simulation/v4. The V5 source model is a verified copy of v4/best.zip. The snapshot manifest is v5/baselines/sha256.json.

## Changes

* A stationary scan clears the old sonar queue, samples every 25 ms and collects up to 30 valid echoes within 50 polls. The filter requires 12 or more readings and a dominant cluster before trimming extremes. Height still must agree with a layer within 3 mm.
* Dark images receive bounded gain. Two matching top-face observations must agree within 2 mm. Missing colours trigger additional sweeps at two radii. A fallen cube outside the normal zone is sought with the same noisy camera and confirmation checks. After a missed grasp the planner tries a different clear orientation or another reachable cube. Instability still stops the attempt.
* RecoveryEnv inherits the revised StackScore. Changes in progress yield intermediate reward. A sustained peak placement load is penalised once as it rises. Retries and collisions cost reward. Final alignment and a five-second stable hold determine successful payoff. The prior reward remains diagnostic only.
* PPO starts from the frozen winner with its saved optimiser and a reset step count. Checkpoints, training failures, validation and benchmark outputs all use v5. Replay draws only from V5 training failures. Neither the validation set nor the benchmark enters training.

## Reproduction

From simulation using the project virtual environment, the commands below start or resume each worker.

    python ppo_train.py --recovery --steps 500000
    python reliability.py baseline --recovery
    python reliability.py select --recovery

The selector scores the starting model and each 100k checkpoint on the same 36 scenarios. The baseline worker runs the existing 1,000-case manifest. The final winner uses the same manifest, reusing the result if the initial policy wins. Compare V4 and V5 step zero to measure controller changes. Compare V5 checkpoints against V5 step zero to measure policy changes. The benchmark has informed controller development, so a fresh holdout will be needed for an independent final estimate.

Run python paired_recovery.py for an additional diagnostic with one fixed layout per combined fault, seeds 5300000 through 5300015. The output v5/paired.json includes both outcomes and event traces. These small samples do not establish physical performance. Camera, sonar, compliance and grip remain simulated.
