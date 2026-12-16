# Physical calibration for 40 mm cubes

This is a stationary data collection procedure. The dry-run ESP32 sketch contains no servo commands. Loading a sketch replaces the existing firmware, and opening a port may reset the board. Keep the arm supported at a fixed pose, disable unintended movement, and keep hands clear of the robot during connection. Back up the current software and obtain the matching factory files first. No firmware upload is performed by these scripts.

## Equipment and pose record

Use a USB data cable, the mounted WonderMV and ultrasonic module, a ruler or callipers, a marked grid fixed to the table, a flat rigid range target and the actual foam cubes. Weigh the cubes together if possible. Record the base position, riser height, sensor mount, camera resolution, exposure settings, lighting, joint settings and whether the arm returned to that pose from above or below. The simulator assumes a 60 mm riser. Record the actual value even if it is zero.

Measure X and Y from the base rotation axis in millimetres. Use +X straight ahead toward the stack marker and +Y to the left looking along +X. Mark the desired centre of the tower. Use separate files per fixed wrist pose and per visible cube plane. A map fitted on a tabletop cube cannot be reused at 80 or 120 mm top height.

## Read-only data collection

1. Use the [LeArm AI vision course](https://wiki.hiwonder.com/projects/LeArm_AI/en/latest/docs/7.AI_Vision_Course.html) and [project setup](README.md) for the matching ESP32 example, support files and WonderMV script. Tune the CanMV threshold editor under working light. Verify each colour separately, then all three together. The current sketch returns one colour result per poll. This does not supply the simulator's full RGB view or orientation.
2. Verify the updated CubeProbe sketch against your installed vendor headers. Confirm the colour result exposes id, x and y. With only the stationary dry-run program active, check the 9600 baud output includes colour, pixel_x, pixel_y and range_mm. Close Serial Monitor before starting the logger. Identify the arm's USB port by unplugging and reconnecting the USB cable and checking Device Manager. Do not guess based on a Bluetooth port.
3. Run this from the project root after replacing COM7 with the verified USB port. Choose a new file for each capture.

       .\.venv\Scripts\python simulation/sensor_calibration.py wrist01.csv --port COM7

4. Place one cube at each measured centre in a 3 by 3 or larger grid covering the visible working area. Keep it still. Enter one line per point. Example commands for two points are shown below. Replace every example with actual grid coordinates and the verified ID. Use fit at nine or more distinct centres, then check at four or more different points between them. Include red (1), green (2) and blue (3) if those match your firmware. The tool requires at least two check points.

       camera fit 130 -40 1
       camera check 145 -20 2

5. For the ultrasonic sensor, measure along the beam from the sensor face to a flat perpendicular target. Use at least four distances covering the actual scan range, plus two independent checks. Example fit distances are 60, 100, 140 and 180 mm. Check at 80 and 160 mm. Confirm the raw units against the ruler. Use the raw values regardless of the sketch's separate 50–100 mm candidate gate.

       range fit 100
       range check 80
       done

6. Fit the captured CSV. The tool records valid polls out of a burst of 20, groups measurements by known position and fits a planar pixel map and a linear range correction. Repeated polls may represent the same camera frame.

       .\.venv\Scripts\python simulation/sensor_calibration.py wrist01.csv

The resulting wrist01.calibration.json contains holdout errors in millimetres. A 1 mm maximum planar error and 1 mm range error are initial engineering targets for this task, never a guarantee of safe or accurate motion. Inspect errors at the edges. If the targets are missed, verify repeatability, correct lens distortion or reduce the calibrated working area. Repeat the range checks with real foam at several orientations, the empty table, nearby cubes and each stacked height. Use separate check distances from the fit points. Record missing readings and false echoes as failures, even when the logger rejects a burst.

## Before any physical transfer

A moving wrist requires a validated map per repeatable view and plane, or camera intrinsics, lens distortion, camera-to-wrist transform, joint calibration and base-to-table registration. Repeat after changing the mount. Confirm arm-mounted gripper occlusion, sensor beam direction, actual servo backlash, finger gap and foam compression. A static planar fit cannot infer a rotated cube's yaw. Add multi-blob or corner output on WonderMV or stream images to the PC before running the current multi-cube planner. Verify physical contact feedback independently. The simulator can observe force at a specific contact and the ultrasound cannot substitute for that. The report is not automatically applied to hardware. The tilted retrieval manoeuvre is for simulation only.
