"""python3 -m lidar_imu_check BAG --imu /imu --ref /ground_truth [thresholds]"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .core import bias_drift, estimate_lag, fit_rate_scale_bias, resample, stationary_check, verdict, wrap, yaw_offset, yaw_rate


def _yaw(q):
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def read_bag(path, imu_topic, ref_topic):
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    imu, ref = [], []
    while r.has_next():
        tp, d, ns = r.read_next()
        t = ns / 1e9
        if tp == imu_topic:
            m = deserialize_message(d, Imu)
            imu.append((t, _yaw(m.orientation), m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z,
                        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
        elif tp == ref_topic:
            m = deserialize_message(d, Odometry)
            ref.append((t, _yaw(m.pose.pose.orientation)))
    return np.array(imu), np.array(ref)


def run(imu, ref, has_orientation=True, still_s=2.0, **thr):
    """imu: (N,8) t,yaw,wx,wy,wz,ax,ay,az ; ref: (M,2) t,yaw. Returns (results dict, verdict lines)."""
    lag = estimate_lag(imu[:, 0], imu[:, 4], ref[:, 0], yaw_rate(ref[:, 0], ref[:, 1]))
    lag['ref_rms'] = float(np.sqrt(np.mean(yaw_rate(ref[:, 0], ref[:, 1]) ** 2)))
    lag_s = 0.0 if not np.isfinite(lag['lag_s']) else lag['lag_s']
    grid = imu[:, 0]
    w_ref = resample(ref[:, 0], yaw_rate(ref[:, 0], ref[:, 1]), grid - lag_s)    # B(t - lag) aligned to A(t)
    fit = fit_rate_scale_bias(imu[:, 4], w_ref)
    off = yaw_offset(imu[:, 1], np.interp(grid - lag_s, ref[:, 0], np.unwrap(ref[:, 1]))) if has_orientation else None
    stat = stationary_check(imu[:, 0], imu[:, 5:8], imu[:, 2:5], still_s)
    drift = bias_drift(grid, imu[:, 4], w_ref)
    return dict(lag=lag, fit=fit, offset=off, still=stat, drift=drift), verdict(lag, fit, off, stat, drift=drift, **thr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='lidar_imu_check', description=__doc__)
    ap.add_argument('bag')
    ap.add_argument('--imu', default='/imu')
    ap.add_argument('--ref', default='/ground_truth', help='nav_msgs/Odometry used as the yaw reference')
    ap.add_argument('--no-orientation', action='store_true', help='the IMU has no orientation: skip the yaw-offset check')
    ap.add_argument('--still', type=float, default=2.0, help='seconds at the start assumed still')
    ap.add_argument('--max-lag', type=float, default=0.02)
    ap.add_argument('--scale-tol', type=float, default=0.05)
    ap.add_argument('--offset-std', type=float, default=0.2, help='rad')
    ap.add_argument('--gravity-tol', type=float, default=0.5)
    ap.add_argument('--bias-tol', type=float, default=0.02)
    a = ap.parse_args(argv)
    imu, ref = read_bag(a.bag, a.imu, a.ref)
    if len(imu) < 50 or len(ref) < 50:
        sys.exit(f'need >= 50 samples; got {len(imu)} on {a.imu} and {len(ref)} on {a.ref}')
    _, lines = run(imu, ref, not a.no_orientation, a.still, max_lag=a.max_lag, scale_tol=a.scale_tol,
                   off_std=a.offset_std, gravity_tol=a.gravity_tol, bias_tol=a.bias_tol)
    for lvl, msg in lines:
        print(f'{lvl:<5} {msg}')
    return 0 if all(lvl == 'PASS' for lvl, _ in lines) else 1


if __name__ == '__main__':
    sys.exit(main())
