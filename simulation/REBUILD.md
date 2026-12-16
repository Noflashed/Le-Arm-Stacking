# Adaptive tower recovery and V6 PPO

**Watch tower recovery.cmd** replays benchmark seed 7000901 with the frozen V5 winner. On this layout the simulator injects a missed grip, then knocks the second cube off the red base with an impulse. The control loop uses a change in the observed tower to invalidate remembered positions, waits to verify the surviving support, and searches again. After rebuilding it limits lateral correction toward the base to half the measured displacement, capped at 1.8 mm. This correction is applied only when two layers have been recovered and the estimated offset exceeds 1 mm. Existing stability checks and the final five-second hold still apply.

The animated excerpt in v6/rebuild.gif slows down the fall and accelerates the search. The verification file v6/replay.json uses simulated cube height for auditing only. Recreate both with demo_rebuild.py --render. Training Studio's Adaptive scan uses this controller with frozen weights. The dashboard also permits retrying recorded V6 failures using the latest policy or validation leader.

The v6/baselines snapshot contains the V5 winner, previous V5 training checkpoints, adaptive scanner source and previous paired results. Original run folders remain separate. The PPO worker loads the winning weights and optimiser, resets the step counter for a 500,000-step budget and resumes from v6/training/latest.zip after a pause.

The default curriculum adds a 20% chance of a fresh fall exercise per draw, split evenly in expectation between isolated and combined falls. The remaining draws use the established curriculum. The score includes the previous alignment, load, stability, collision and retry terms. The incremental efficiency penalty totals at most one point per episode, computed as 0.005 per simulated second plus 0.006 per radian of absolute base rotation. Scanning and recovery are scripted, while PPO adjusts grasp and placement. Real hardware has not been exercised.

The following commands use the project virtual environment from simulation. Each worker has an independent lock.

    python ppo_train.py --rebuild --steps 500000
    python reliability.py baseline --rebuild
    python reliability.py select --rebuild

The evaluation baseline is the frozen winner using the V6 controller. Selection compares every 100,000 steps on matched validation cases. The 1,000 scenarios include development examples and are not an independent estimate of generalisation.
