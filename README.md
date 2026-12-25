# lidar_imu_check

Checks an IMU against a reference (odometry or ground truth) in a rosbag2, before you blame the lidar-inertial SLAM. Built after a LIO run where the IMU yaw offset was -90 deg in an old bag and 0 deg on a fresh start: a stored offset is not safe, you have to check it at the start of each run.

```bash
python3 -m lidar_imu_check BAG --imu /imu --ref /ground_truth
```

Prints PASS or WARN per check and exits 0 only if all pass:

- **Reference:** `--ref` takes Odometry, PoseStamped or PoseWithCovarianceStamped, so a lidar odometry or scan matcher pose topic works when there is no ground truth. Then the yaw offset is the lidar-IMU yaw mount, and lag and scale hold if the lidar pose is smooth and fast enough (10 Hz is enough for the synthetic test). Only the message handling is unit-tested; no real bag was run.
- **Lag:** IMU yaw rate against the reference yaw rate, by cross-correlation (+-0.5 s, sub-sample). Positive lag = the IMU is delayed.
- **Scale and bias:** least squares `w_imu = scale * w_ref + bias` after removing the lag.
- **Yaw offset:** circular mean and spread of `yaw_imu - yaw_ref`. A large spread means the offset is not constant.
- **At rest:** over the first `--still` seconds, `|acc|` against 9.81 m/s2 and the gyro bias. If the gyro is moving in that window the checks are skipped with a warning.

- **Gyro bias drift:** bias estimated in four slices of the log; a spread above 0.01 rad/s warns.
- **Gravity tilt at rest:** angle between the mean rest acceleration and the IMU z axis; above 5 degrees warns (mounting tilt or roll/pitch offset).

If the robot barely turned, the lag line says so and states the motion needed (about 0.2 rad/s or more for several seconds); any WARN makes the exit code 1.

This is a quick pre-run sanity check, not a calibration: for a full LiDAR-IMU time offset and extrinsics use a calibration tool such as LI-Init or LI-Calib; Kalibr covers camera-IMU only.

Thresholds are arguments (`--max-lag`, `--scale-tol`, `--offset-std`, `--gravity-tol`, `--bias-tol`): declare them before the run.

## Tested with rosnav
Not yet tested on a real IMU: the [rosnav](https://github.com/darshmenon/rosnav) project has no local bag with `/imu`, so the checks are verified on synthetic signals only (known lag, scale, bias and offset recovered within tolerance).

As a smoke test only, the tool was pointed at a rosnav Gazebo run's `/odom` angular twist against `/ground_truth` instead of an IMU: lag 16 ms, yaw-rate scale 1.03, offset +0.9 degrees (spread 0.3 degrees). That is odometry against ground truth, not an IMU result, and the gravity check passed only because the value was supplied by hand.

## Limits
- The robot must turn during the log; with little yaw motion the lag is reported as unreliable.
- Yaw only (planar robots). No roll/pitch or accelerometer bias check beyond gravity.
- Needs ROS 2 (`rosbag2_py`) for the command line; `lidar_imu_check.core` needs only numpy.
- Tested on synthetic signals with a known lag, scale, bias and offset. No real `/imu` bag was available: the only real-data run used a simulated robot's `/odom` angular twist against `/ground_truth` (16 ms, scale 1.03), which is not an IMU.

Apache-2.0.

## Works well with

| Repo | How |
|---|---|
| [lio-vio-fusion-tools](https://github.com/darshmenon/lio-vio-fusion-tools) | fusion helpers after inputs pass |
| [slam_doctor](https://github.com/darshmenon/slam_doctor) | live check |

More robotics tools and stacks: [github.com/darshmenon](https://github.com/darshmenon?tab=repositories). If this helps you, a star on the repos you use is appreciated.
