# Changelog

## Unreleased
- README: "Tested with rosnav" section (synthetic only; odometry smoke test).

## 0.1.0
- First release: `python3 -m lidar_imu_check BAG --imu /imu --ref /ground_truth` checks IMU lag (cross-correlation), yaw-rate scale and bias, yaw offset and its spread, and gravity and gyro bias at rest, with PASS/WARN against thresholds given as arguments. 7 unit tests on synthetic signals with known faults; not yet run on a real IMU bag.
