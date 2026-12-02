"""lidar_imu_check core: pure numpy checks for an IMU against a reference (odometry or ground truth).

All functions take plain arrays (times in seconds). Conventions:
  lag > 0   means signal A is DELAYED relative to B:  A(t) ~ B(t - lag)
  yaw offset = yaw_A - yaw_B (radians, wrapped to (-pi, pi])
"""
from __future__ import annotations

import numpy as np


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def yaw_rate(t, yaw):
    """Rate (rad/s) from a yaw series: unwrap, then central differences. Returns an array the length of t."""
    t = np.asarray(t, float)
    y = np.unwrap(np.asarray(yaw, float))
    return np.gradient(y, t)


def resample(t, x, grid):
    return np.interp(grid, np.asarray(t, float), np.asarray(x, float))


def estimate_lag(t_a, a, t_b, b, max_lag=0.5, dt=0.005):
    """Lag (s) of A relative to B from cross-correlation of the two rate signals on a common grid.
    Searches +-max_lag, parabolic sub-sample refinement. Returns dict(lag_s, corr, n)."""
    t0, t1 = max(t_a[0], t_b[0]) + max_lag, min(t_a[-1], t_b[-1]) - max_lag
    if t1 - t0 < 4 * max_lag:
        return dict(lag_s=float('nan'), corr=float('nan'), n=0)
    grid = np.arange(t0, t1, dt)
    ref = resample(t_b, b, grid)
    ref = ref - ref.mean()
    shifts = np.arange(-int(max_lag / dt), int(max_lag / dt) + 1)
    c = np.empty(len(shifts))
    for i, s in enumerate(shifts):
        # A(t) ~ B(t - lag): compare A at t with B at t - s*dt
        sig = resample(t_a, a, grid + s * dt)
        sig = sig - sig.mean()
        den = np.linalg.norm(sig) * np.linalg.norm(ref)
        c[i] = float(sig @ ref / den) if den > 0 else 0.0
    k = int(np.argmax(c))
    frac = 0.0
    if 0 < k < len(c) - 1:
        d = c[k - 1] - 2 * c[k] + c[k + 1]
        frac = 0.5 * (c[k - 1] - c[k + 1]) / d if d != 0 else 0.0
    return dict(lag_s=float((shifts[k] + frac) * dt), corr=float(c[k]), n=int(len(grid)))


def fit_rate_scale_bias(w_a, w_b):
    """Least squares w_a = scale * w_b + bias on already-aligned samples. Returns dict(scale, bias, r2)."""
    w_a, w_b = np.asarray(w_a, float), np.asarray(w_b, float)
    A = np.stack([w_b, np.ones_like(w_b)], 1)
    (s, b), *_ = np.linalg.lstsq(A, w_a, rcond=None)
    res = w_a - (s * w_b + b)
    ss = float(np.sum((w_a - w_a.mean()) ** 2))
    return dict(scale=float(s), bias=float(b), r2=float(1 - np.sum(res ** 2) / ss) if ss > 0 else float('nan'))


def yaw_offset(yaw_a, yaw_b):
    """Circular mean and spread of (yaw_a - yaw_b). A large spread = the offset is NOT constant (re-calibrate
    after the robot starts, not from a stored value). Returns dict(offset_rad, std_rad)."""
    d = wrap(np.asarray(yaw_a, float) - np.asarray(yaw_b, float))
    z = np.exp(1j * d).mean()
    R = abs(z)
    return dict(offset_rad=float(np.angle(z)), std_rad=float(np.sqrt(-2 * np.log(max(R, 1e-12)))))


def stationary_check(t, acc, gyro, seconds=2.0):
    """First `seconds` of the log, assumed still. acc, gyro: (N,3). Returns |acc| mean, gyro bias and std, and
    the gyro std so a moving start can be told apart from a bias."""
    t = np.asarray(t, float)
    m = t <= t[0] + seconds
    acc, gyro = np.asarray(acc, float)[m], np.asarray(gyro, float)[m]
    return dict(n=int(m.sum()), acc_norm=float(np.linalg.norm(acc, axis=1).mean()),
                gyro_bias=[float(x) for x in gyro.mean(0)], gyro_std=float(gyro.std(0).max()))


def verdict(lag, fit, off, stat, max_lag=0.02, scale_tol=0.05, off_std=0.2, gravity_tol=0.5, bias_tol=0.02, min_corr=0.8, moving_std=0.05):
    """PASS/WARN lines from the results above. Thresholds are arguments: declare them before the run."""
    out = []
    if not np.isfinite(lag['lag_s']) or lag['corr'] < min_corr:
        out.append(('WARN', f"rate correlation {lag['corr']:.2f} < {min_corr}: lag estimate unreliable (robot barely turned?)"))
    elif abs(lag['lag_s']) > max_lag:
        out.append(('WARN', f"IMU lag {lag['lag_s'] * 1000:.0f} ms exceeds {max_lag * 1000:.0f} ms"))
    else:
        out.append(('PASS', f"IMU lag {lag['lag_s'] * 1000:.0f} ms"))
    out.append(('PASS' if abs(fit['scale'] - 1) <= scale_tol else 'WARN', f"yaw-rate scale {fit['scale']:.3f}, bias {fit['bias']:+.4f} rad/s, r2 {fit['r2']:.2f}"))
    if off is not None:
        out.append(('PASS' if off['std_rad'] <= off_std else 'WARN', f"yaw offset {np.degrees(off['offset_rad']):+.1f} deg, spread {np.degrees(off['std_rad']):.1f} deg" + ('' if off['std_rad'] <= off_std else ' - not constant, calibrate after start')))
    if stat is not None and stat['gyro_std'] > moving_std:
        out.append(('WARN', f"first seconds are not still (gyro std {stat['gyro_std']:.3f} rad/s > {moving_std}): gravity and bias checks skipped"))
    elif stat is not None:
        g = stat['acc_norm']
        out.append(('PASS' if abs(g - 9.81) <= gravity_tol else 'WARN', f"|acc| at rest {g:.2f} m/s2 (9.81 expected)"))
        b = max(abs(x) for x in stat['gyro_bias'])
        out.append(('PASS' if b <= bias_tol else 'WARN', f"gyro bias {b:.4f} rad/s (std {stat['gyro_std']:.4f})"))
    return out
