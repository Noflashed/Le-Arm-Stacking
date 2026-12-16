# LeArm AI stacking

[Start here for the V8 Training Studio and Codex handoff](CODEX_HANDOFF.md)

[Physical camera and range calibration](CALIBRATION.md) · [Combined recovery training](simulation/COMBOS.md)

Open **LeArm Training Studio.cmd** for the three-cube camera, ultrasonic and gentle placement experiment. See [training lab instructions and results](simulation/README.md). The two-cube viewer and ESP32 dry run below are separate earlier experiments.

## LeArm AI cube probe

This ESP32 sketch monitors one fixed pickup area. It sends no movement commands.
It uses the colour IDs and 50â€“100 mm sensor window from Hiwonder's sorting example.
That range is measured from the sensor. It is not the arm's reach.

## Set up a new PC

1. Confirm the installed core is ESP32. Save any customised programs and obtain the factory restore files before flashing. Uploading replaces the program on the selected board.
2. With power off, install the ultrasonic module per [Hiwonder lesson 7.2.2](https://wiki.hiwonder.com/projects/LeArm_AI/en/latest/docs/7.AI_Vision_Course.html). Keep the camera in its normal mount.
3. Follow the [programming setup](https://wiki.hiwonder.com/projects/LeArm_AI/en/latest/docs/4.Programming_Tool_InstallationIntroduction.html) for Arduino IDE, ESP32 support, LeArm_Kinematics_lib and u8g2. Obtain the LeArm AI course examples from Hiwonder.
4. Use the matching WonderMV colour recognition script from lesson 7.2 in CanMV IDE if the camera is not already running it. Check that its screen responds to a red, green or blue cube.
5. Duplicate the complete ESP32 Colour Sorting project from 7.2.2. Replace the contents of its main .ino with CubeProbe/CubeProbe.ino and copy StackPlan.h beside it. Keep the vendor support files and only one setup/loop pair. Set pieceHeightMm to the measured edge of a cube. Verify and upload to the ESP32.

## Dry run

Open Serial Monitor at 9600 baud. With the arm stationary, put one cube directly ahead in view of both sensors. Check the ID (1 red, 2 green, 3 blue) and range. Three matching in-range polls enable a candidate. Polls may repeat camera frames.

Send p while the candidate is visible to simulate a successful placement. Remove the cube until the display returns to Searching. Present another cube. The predicted support height should now equal one cube edge. Send p again for COMPLETE. Send r to reset. Power cycling also clears the count.

Compare the readings with an empty table, an off-centre cube and a second nearby object. A colour match does not establish shape, alignment or whether the echo came from that cube. Before enabling motion, calibrate the pickup pose, gripper width, stack location and vertical clearance. Keep the stack outside the pickup view. Verify placement before advancing a real layer count.

## PC test

From a Visual Studio Developer PowerShell in the project root, run

    cl /EHsc tests/plan.cpp
    .\plan.exe

This checks StackPlan only. The sensor sketch requires the vendor project and hardware.

## MuJoCo stacking experiment (PC only)

Double-click **Watch stacking.cmd** to run a two-cube trial with the HiWonder CAD meshes. The window closes after the final hold. The console shows centre errors. To repeat the setup on a fresh Windows checkout, save the official drawing linked below as simulation/LeArm.3dm and run these commands from the project root with Python 3.12.

    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r simulation/requirements.txt
    .\.venv\Scripts\python simulation/extract.py
    .\.venv\Scripts\python simulation/stack.py --view

The 437 MB drawing and generated meshes are local and excluded from Git. Extraction uses object indices specific to the 2110-object Rhino file. It groups the second assembly by link and colour and simplifies embedded render triangles. Re-run extraction only when rebuilding the meshes.

### Experiments

    .\.venv\Scripts\python simulation/stack.py --view --blocks 3 --riser 60
    .\.venv\Scripts\python simulation/stack.py --grams 3 --softness 8 --release 1
    .\.venv\Scripts\python simulation/stack.py --offset 14
    .\.venv\Scripts\python simulation/test_stack.py

The default uses 40 mm foam cubes with assumed 3 g mass, friction coefficient 0.95 and compliant contacts (8 ms MuJoCo time constant). The bodies retain their shape. Set --grams from a scale and tune --softness using measured compressibility and grip slip. The pads close to a commanded gap of 38.8 mm. Check real gripper opening, servo limits and mounting offsets. No hardware commands are sent.

The stock-base trial uses a 109 mm target radius, 76 mm carry height and 92 mm final retreat. The three-layer trial assumes a hypothetical 60 mm riser, 129 mm radius and 138 mm carry height. For the stock setup the third release with a vertical tool would put the wrist about 169 mm above the shoulder at a horizontal distance of 99 mm. That requires about 196 mm of reach from two links totalling 192 mm. Other grasp angles or station positions could change this result.

The --offset option shifts all pickup positions along world Y in mm. A 14 mm offset is an intentional failure case. --release sets the drop clearance in mm. A pass requires all cube centres within 3 mm of their targets for three seconds after withdrawal, with no detected arm collisions or arm support during settling. A failed trial exits with code 1.

### Geometry and limits

[HiWonder's LeArm AI appendix](https://wiki.hiwonder.com/projects/LeArm_AI/en/latest/docs/Appendix.html) links to LeArm Resources. Under [Technical Parameters & Diagram](https://drive.google.com/drive/folders/1kiQmw8ejsblMqPfhvAry-m7a-HUJXGyh) download [Robotic Arm Schematics.3dm](https://drive.google.com/file/d/1nnS4vcl5M0Qn77ZzuI08aDC74bWVfbex/view).

The second CAD assembly has approximate shoulder, elbow and wrist pivot coordinates in the YZ plane of (44.5, 93.7), (118.1, 167.3) and (55.8, 229.6) mm. Their distances give about 104 and 88 mm. Finger pads near Y = -106 mm suggest a 162 mm tool length.

The rendered meshes move with five rotary axes and two sliding fingers. Contact and inertia use simpler shapes. The gripper linkage is approximate and some fittings are grouped with neighbouring links. Cubes are held by friction. The controller uses inverse kinematics, gravity compensation, known separate pickup stations and estimated joint limits, gains and masses. Camera, ultrasonic feedback, servo backlash, foam deformation and real-world calibration remain outside this test. No learned policy is used.
