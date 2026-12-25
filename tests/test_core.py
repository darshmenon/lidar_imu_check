import numpy as np

from lidar_imu_check import estimate_lag, fit_rate_scale_bias, stationary_check, verdict, wrap, yaw_offset, yaw_rate
from lidar_imu_check.cli import run


def _truth(T=30.0, hz=100.0, seed=0):
    t = np.arange(0, T, 1 / hz)
    w = 0.8 * np.sin(2 * np.pi * 0.2 * t) + 0.4 * np.sin(2 * np.pi * 0.57 * t + 1.0)
    w = w * np.clip((t - 3.0) / 1.0, 0.0, 1.0)                  # robot still for the first 3 s
    return t, w


def _yaw(t, w):
    dt = t[1] - t[0]
    return np.cumsum(w) * dt - 0.5 * w * dt                      # trapezoid: yaw consistent with w at the same stamps


def test_lag_recovered():
    t, w = _truth()
    for lag in (0.03, -0.045, 0.0):
        a = np.interp(t - lag, t, w)                      # A(t) = B(t - lag)
        est = estimate_lag(t, a, t, w, max_lag=0.2)
        assert abs(est['lag_s'] - lag) < 0.003 and est['corr'] > 0.99


def test_scale_and_bias_recovered():
    t, w = _truth()
    f = fit_rate_scale_bias(1.04 * w + 0.01, w)
    assert abs(f['scale'] - 1.04) < 1e-6 and abs(f['bias'] - 0.01) < 1e-6 and f['r2'] > 0.999999


def test_yaw_offset_constant_and_not_constant():
    y = np.cumsum(np.full(500, 0.01))
    c = yaw_offset(y - np.pi / 2, y)
    assert abs(wrap(c['offset_rad'] + np.pi / 2)) < 1e-9 and c['std_rad'] < 1e-6
    d = yaw_offset(y + np.linspace(0, 3.0, 500), y)           # offset drifts by 3 rad
    assert d['std_rad'] > 0.5


def test_yaw_rate_unwraps():
    t = np.arange(0, 10, 0.01)
    yaw = wrap(0.7 * t)                                       # crosses +-pi several times
    assert np.allclose(yaw_rate(t, yaw)[5:-5], 0.7, atol=1e-6)


def test_stationary_gravity_and_bias():
    rng = np.random.default_rng(0)
    t = np.arange(0, 5, 0.01)
    acc = np.tile([0.0, 0.0, 9.81], (len(t), 1)) + rng.normal(0, 0.02, (len(t), 3))
    gyro = np.tile([0.0, 0.0, 0.015], (len(t), 1)) + rng.normal(0, 0.002, (len(t), 3))
    s = stationary_check(t, acc, gyro, 2.0)
    assert abs(s['acc_norm'] - 9.81) < 0.02 and abs(s['gyro_bias'][2] - 0.015) < 0.001


def test_end_to_end_run_flags_known_faults():
    t, w = _truth(T=40.0)
    yaw_ref = _yaw(t, w)
    ref = np.stack([t, yaw_ref], 1)
    imu_w = np.interp(t - 0.05, t, w) * 1.0 + 0.03                         # 50 ms lag, 0.03 rad/s bias
    imu_yaw = np.interp(t - 0.05, t, yaw_ref) + np.pi / 2
    acc = np.tile([0.0, 0.0, 9.0], (len(t), 1))                            # wrong gravity
    imu = np.column_stack([t, imu_yaw, np.zeros(len(t)), np.zeros(len(t)), imu_w, acc])
    res, lines = run(imu, ref)
    assert abs(res['lag']['lag_s'] - 0.05) < 0.006
    assert abs(res['fit']['bias'] - 0.03) < 0.003
    assert abs(wrap(res['offset']['offset_rad'] - np.pi / 2)) < 0.02
    codes = [l for l, _ in lines]
    assert codes.count('WARN') >= 3          # lag, gravity, gyro bias


def test_clean_inputs_pass():
    t, w = _truth(T=40.0)
    yaw_ref = _yaw(t, w)
    imu = np.column_stack([t, yaw_ref, np.zeros(len(t)), np.zeros(len(t)), w, np.zeros(len(t)), np.zeros(len(t)), np.full(len(t), 9.81)])
    res, lines = run(imu, np.stack([t, yaw_ref], 1))
    assert all(l == 'PASS' for l, _ in lines), lines


def test_yaw_rate_repeated_stamps_no_warning():
    import warnings
    import numpy as np
    from lidar_imu_check.core import yaw_rate
    t = np.repeat(np.arange(0, 5, 0.1), 2)
    yaw = 0.5 * t
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = yaw_rate(t, yaw)
    assert len(w) == len(t) and np.allclose(w, 0.5)


def test_gyro_bias_drift_and_mounting_tilt_warn():
    t, w = _truth(T=40.0)
    yaw_ref = _yaw(t, w)
    drift = 0.04 * t / t[-1]                                         # bias ramps from 0 to 0.04 rad/s
    acc = np.tile([np.sin(np.radians(12)) * 9.81, 0.0, np.cos(np.radians(12)) * 9.81], (len(t), 1))
    imu = np.column_stack([t, yaw_ref, np.zeros(len(t)), np.zeros(len(t)), w + drift, acc])
    res, lines = run(imu, np.stack([t, yaw_ref], 1))
    msgs = " ".join(m for l, m in lines if l == 'WARN')
    assert res['drift']['drift'] > 0.02 and 'bias drift' in msgs and 'gravity tilt' in msgs


def test_unreliable_lag_says_what_motion_is_needed():
    t = np.arange(0, 30, 0.01)
    w = np.zeros_like(t)
    imu = np.column_stack([t, np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t)), w + 0.001 * np.sin(t), np.zeros(len(t)), np.zeros(len(t)), np.full(len(t), 9.81)])
    _, lines = run(imu, np.stack([t, np.zeros(len(t))], 1))
    assert any('turn at 0.2 rad/s' in m for _, m in lines)


def test_ref_orientation_accepts_odometry_posestamped_and_covariance():
    from types import SimpleNamespace as N
    from lidar_imu_check.cli import ref_orientation, _yaw
    q = N(x=0.0, y=0.0, z=np.sin(0.3), w=np.cos(0.3))
    odom = N(pose=N(pose=N(orientation=q)))      # Odometry / PoseWithCovarianceStamped
    stamped = N(pose=N(orientation=q))           # PoseStamped
    bare = N(orientation=q)                      # Pose
    for m in (odom, stamped, bare):
        assert abs(_yaw(ref_orientation(m)) - 0.6) < 1e-9
    assert ref_orientation(N(data=1)) is None


def test_lidar_style_reference_without_ground_truth_gives_same_lag():
    # a lidar odometry yaw is smooth and has a fixed mount offset: lag and scale must still be recovered
    t = np.arange(0, 40, 0.01)
    w = 0.6 * np.sin(0.5 * t) + 0.3 * np.sin(1.3 * t)
    yaw_ref = np.cumsum(w) * 0.01 + 0.7                       # lidar frame, offset 0.7 rad
    t_ref = t[::10]; yaw_ref = yaw_ref[::10]                  # 10 Hz scan matcher
    wi = np.interp(t - 0.03, t, w)                            # IMU delayed 30 ms
    imu = np.column_stack([t, np.zeros_like(t), 0 * t, 0 * t, wi, 0 * t, 0 * t, 9.81 + 0 * t])
    from lidar_imu_check.cli import run
    res, _ = run(imu, np.column_stack([t_ref, yaw_ref]), has_orientation=False)
    assert abs(res['lag']['lag_s'] - 0.03) < 0.01
    assert abs(res['fit']['scale'] - 1) < 0.05
