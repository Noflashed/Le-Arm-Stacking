# Combined recovery training

Restart LeArm Training Studio.cmd. Choose a combination such as fallen+slip. Run edge uses the single-fault 100k checkpoint, Run combos uses the latest combined checkpoint, and Compare cases pairs both policies on the same seed across all 16 combinations. Both use the same updated planner. Train combos adds another 100,000 decisions after a completed run. The original baseline and single-fault checkpoint remain separate.

Each shuffled deck has 16 entries, including nine with fallen towers. The fixture tracks each fault independently so a missed grip can precede a fall. Check [training outcomes](combo_run/episodes.csv) and [paired retests](combo_run/recovery_checks.csv). A requested fault can be skipped if the trial ends earlier. Instability stops are deliberate and are not counted as successful towers.

A detected height loss triggers a new inventory and an outer sweep when a colour is missing. For a visible piece beyond the vertical pickup zone, the planner can tilt the wrist and pull it inwards with the pads. This is limited to estimated radii of 186–238 mm, clear radial paths and two attempts. Each attempt checks joint limits and uses a fresh scan. The scorer measures tilt against the nearest cube face so landing on another face is allowed. These guardrails are simulation heuristics. They do not guarantee recovery or authorise physical movements.

    .\.venv\Scripts\python simulation/ppo_train.py --combo --steps 100000
    .\.venv\Scripts\python simulation/edge_benchmark.py --combo --seed 85221
    .\.venv\Scripts\python simulation/replay.py --case fallen+slip --seed 85221

The first command specifies a cumulative target within combo_run. The first run started from edge_run/step_100000.zip. Decisions to search, pull back and retry are programmed. PPO learns bounded movement corrections. The nominal hardware parameters still require measurement before any physical trial.
