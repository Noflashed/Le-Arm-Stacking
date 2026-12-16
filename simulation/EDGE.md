# Edge-case controller and PPO

Open **LeArm Training Studio.cmd**. The default seed 84000 and cluster scenario demonstrate temporary relocation. Choose a scenario, then use **Run stack** for the scripted planner, **Replay original 100k** for the frozen PPO corrections, or **Run edge PPO** for the newest edge checkpoint. **Compare cases** runs all twelve scenarios twice at the displayed seed. Both agents use the same new planner and frozen vision weights so only PPO corrections vary. See the per-trial results and action history in edge_run/benchmark_*.csv. Select classic for the original fixed-order task. Classic 100 remains the original non-PPO benchmark.

**Train edge PPO** resumes an interrupted run or adds 100,000 steps to a completed one. **Pause PPO** saves at the next rollout. The edge model starts from baseline_100k/step_100000.zip and counts additional steps from zero. Its files and logs live under edge_run. The original ppo_run and frozen baseline_100k files remain separate. The snapshot contains source for reference and uses the project's local CAD meshes. Training new vision weights separately does not change the frozen weights used in edge mode.

## Scenarios

- **normal** uses the wider random table layouts. All picks use oriented cube and swept pad clearance checks, alternative wrist angles, and clearance-based ordering.
- **touching** and **cluster** place two or three cubes edge-to-edge. The controller can lift an accessible end piece to a free staging area and rescan.
- **restricted** uses a 12 to 14 mm gap. Where the pad fits, the controller slides a cube aside, withdraws and checks the new layout. Unsupported gaps or blocked approaches can result in a stop.
- **shift** moves the base 3 mm after release. **moving** moves it 3.5 mm during transfer. The wrist checks the support before pickup and again while carrying. It does not continuously track movement through release.
- **miss** withholds closure once. **slip** opens the gripper during lift. Simulated finger effort triggers withdrawal and a new scan with at most two retries.
- **noise** adds a wrist offset and uses the reference check. **partial** starts with a single base already in place.
- **fallen** strikes the top of a two-cube tower. The controller reconciles the visible base and rescans for the lost piece. A cube outside the reachable, visible area may require human intervention. [Example replay](fallen.gif).
- **unstable** shifts the second layer 14 mm sideways. The expected outcome is to withhold the third placement. The planner checks measured lateral offsets and the projected equal-mass load over the lower faces. This is a conservative estimate rather than a guarantee of stability.

Order, separation, retries and stability checks use programmed rules. PPO learns bounded movement corrections during pickups, transfers and releases. It does not learn the choice of recovery strategy. Scene faults are injected by the test fixture. Scoring uses simulator poses and the gentle descent still requires virtual force feedback. Relative error includes adjacent horizontal misalignment and height deviation over five seconds, with a 3 mm threshold. Edge mode allows up to 9 mm absolute centre error and checks tilt. Classic mode retains its 3 mm absolute threshold. Results across those two modes are not directly comparable.

## Reproduce from project root

    .\.venv\Scripts\python simulation/edge_benchmark.py --seed 86701 --checkpoint simulation/edge_run/step_100000.zip
    .\.venv\Scripts\python simulation/replay.py --case fallen --seed 84000
    .\.venv\Scripts\python -m unittest discover -s simulation
    .\.venv\Scripts\python simulation/ppo_train.py --edge --steps 100000

The edge training deck contains 20 scenarios shuffled per cycle. The 100,000-step run completed 88 episodes, with 82 stacks, four intentional instability stops and two unsuccessful fallen-tower recoveries. The training dashboard counts stops separately from successful stacks only in the paired benchmark summary. See [training history](edge_run/episodes.csv). Every test is simulated on the 60 mm riser with idealised contacts and sensing. No hardware commands are issued.
