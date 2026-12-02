# Contributing

- The checks live in `lidar_imu_check/core.py` and are pure numpy: add a test in `tests/test_core.py` with a synthetic signal that has a known lag, scale, bias or offset.
- The command line (`lidar_imu_check/cli.py`) reads rosbag2 and needs ROS 2; keep bag reading out of `core.py`.
- Run `python3 -m pytest tests -q` before sending a change. One-line commit messages, no prefixes.
- Thresholds are arguments on purpose: declare them before a run and do not change them after seeing the result.
