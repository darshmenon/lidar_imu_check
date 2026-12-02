# lidar_imu_check

Checks an IMU against a reference (odometry or ground truth) in a rosbag2, before you blame the lidar-inertial SLAM. Built after a LIO run where the IMU yaw offset was -90 deg in an old bag and 0 deg on a fresh start: a stored offset is not safe, you have to check it at the start of each run.

```bash
python3 -m lidar_imu_check BAG --imu /imu --ref /ground_truth
```

Prints PASS or WARN per check and exits 0 only if all pass:

- **Lag:** IMU yaw rate against the reference yaw rate, by cross-correlation (+-0.5 s, sub-sample). Positive lag = the IMU is delayed.
- **Scale and bias:** least squares `w_imu = scale * w_ref + bias` after removing the lag.
- **Yaw offset:** circular mean and spread of `yaw_imu - yaw_ref`. A large spread means the offset is not constant.
- **At rest:** over the first `--still` seconds, `|acc|` against 9.81 m/s2 and the gyro bias. If the gyro is moving in that window the checks are skipped with a warning.

Thresholds are arguments (`--max-lag`, `--scale-tol`, `--offset-std`, `--gravity-tol`, `--bias-tol`): declare them before the run.

## Limits
- The robot must turn during the log; with little yaw motion the lag is reported as unreliable.
- Yaw only (planar robots). No roll/pitch or accelerometer bias check beyond gravity.
- Needs ROS 2 (`rosbag2_py`) for the command line; `lidar_imu_check.core` needs only numpy.
- Tested on synthetic signals with a known lag, scale, bias and offset. No real `/imu` bag was available: the only real-data run used a simulated robot's `/odom` angular twist against `/ground_truth` (16 ms, scale 1.03), which is not an IMU.

Apache-2.0.
