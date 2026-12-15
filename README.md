# LeArm AI cube probe

This ESP32 sketch monitors one fixed pickup area. It sends no movement commands.
It uses the colour IDs and 50–100 mm sensor window from Hiwonder's sorting example.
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
