"""
dq_numpy_utils.py – NumPy utilities for dual-quaternion NMPC.

All functions work on standard Python / NumPy types (no CasADi).

Dual Quaternion convention:
    Q = [qr(4), qd(4)]  (8-vector)
    Pose:  Q = q_rot + ε (1/2) t * q_rot

Quaternion convention: Hamilton form  q = [qw, qx, qy, qz]  (scalar first).

Sections
--------
1. Quaternion operations    (product, conjugate, from Euler)
2. Dual quaternion ops      (from_pose, get_trans, get_quat)
3. Dual quaternion RK4      (kinematics integration)
"""

import math
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
#  1.  Quaternion operations
# ══════════════════════════════════════════════════════════════════════════════

def quat_product_numpy(p, q):
    """Hamilton product  p ⊗ q  (NumPy).

    Parameters
    ----------
    p, q : ndarray (4,)  – quaternions [qw, qx, qy, qz].

    Returns
    -------
    result : ndarray (4,)
    """
    H = np.array([
        [p[0], -p[1], -p[2], -p[3]],
        [p[1],  p[0], -p[3],  p[2]],
        [p[2],  p[3],  p[0], -p[1]],
        [p[3], -p[2],  p[1],  p[0]],
    ])
    return H @ q


def euler_to_quaternion(roll, pitch, yaw):
    """ZYX Euler angles → quaternion [qw, qx, qy, qz] (scalar first)."""
    cy = math.cos(yaw   * 0.5);  sy = math.sin(yaw   * 0.5)
    cp = math.cos(pitch * 0.5);  sp = math.sin(pitch * 0.5)
    cr = math.cos(roll  * 0.5);  sr = math.sin(roll  * 0.5)

    qw =  cr * cp * cy + sr * sp * sy
    qx =  sr * cp * cy - cr * sp * sy
    qy =  cr * sp * cy + sr * cp * sy
    qz =  cr * cp * sy - sr * sp * cy
    return np.array([qw, qx, qy, qz])


def quaternion_to_euler(q):
    """Quaternion [qw, qx, qy, qz] → ZYX Euler [roll, pitch, yaw] (rad)."""
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx**2 + qy**2)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy**2 + qz**2)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw])


def quat_rotate_numpy(q, v):
    """Rotate vector v by quaternion q:  v' = q ⊗ [0,v] ⊗ q*.

    Parameters
    ----------
    q : ndarray (4,)  – quaternion [qw, qx, qy, qz].
    v : ndarray (3,)  – 3D vector.

    Returns
    -------
    v_rot : ndarray (3,)
    """
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])
    return R @ v


# ══════════════════════════════════════════════════════════════════════════════
#  2.  Dual quaternion operations
# ══════════════════════════════════════════════════════════════════════════════

def dq_from_pose_numpy(quat, trans):
    """Build a unit dual quaternion from rotation quaternion + translation.

    Q = q_rot + ε (1/2) t * q_rot

    Parameters
    ----------
    quat  : ndarray (4,)  – rotation quaternion [qw, qx, qy, qz].
    trans : ndarray (3,)  – translation [tx, ty, tz].

    Returns
    -------
    dq : ndarray (8,)  – dual quaternion [qr(4), qd(4)].
    """
    t_pure = np.array([0.0, trans[0], trans[1], trans[2]])
    q_r = quat
    q_d = 0.5 * quat_product_numpy(t_pure, q_r)
    return np.concatenate([q_r, q_d])


def dq_get_translation_numpy(dq):
    """Extract translation quaternion [0, tx, ty, tz] from a dual quaternion.

    t = 2 · Qd ⊗ Qr*

    Parameters
    ----------
    dq : ndarray (8,)  – dual quaternion.

    Returns
    -------
    t : ndarray (4,)  – [0, tx, ty, tz].
    """
    qr = dq[0:4]
    qd = dq[4:8]
    qr_c = np.array([qr[0], -qr[1], -qr[2], -qr[3]])
    return 2.0 * quat_product_numpy(qd, qr_c)


def dq_get_position_numpy(dq):
    """Extract position [tx, ty, tz] from a dual quaternion.

    Parameters
    ----------
    dq : ndarray (8,)  – dual quaternion.

    Returns
    -------
    pos : ndarray (3,)  – [tx, ty, tz].
    """
    t = dq_get_translation_numpy(dq)
    return t[1:4]


def dq_get_quaternion_numpy(dq):
    """Extract rotation quaternion from a dual quaternion.

    Parameters
    ----------
    dq : ndarray (8,)  – dual quaternion.

    Returns
    -------
    q : ndarray (4,)  – rotation quaternion [qw, qx, qy, qz].
    """
    return dq[0:4]


def dq_hemisphere_correction(dq_current, dq_previous):
    """Ensure the current dual quaternion is in the same hemisphere as previous.

    Flips dq if  dot(qr_current, qr_previous) < 0.

    Parameters
    ----------
    dq_current  : ndarray (8,)
    dq_previous : ndarray (8,)

    Returns
    -------
    dq_corrected : ndarray (8,)
    """
    if np.dot(dq_current[0:4], dq_previous[0:4]) < 0:
        return -dq_current
    return dq_current


# ══════════════════════════════════════════════════════════════════════════════
#  3.  Dual quaternion RK4 integration
# ══════════════════════════════════════════════════════════════════════════════

def _dq_dot_numpy(dq, twist):
    """Dual quaternion derivative (NumPy).

    Parameters
    ----------
    dq    : ndarray (8,)  – dual quaternion.
    twist : ndarray (6,)  – [ωx, ωy, ωz, vx, vy, vz].

    Returns
    -------
    dq_dot : ndarray (8,)
    """
    qr = dq[0:4]
    qd = dq[4:8]

    K_quat = 10.0
    norm_r = np.linalg.norm(qr)
    quat_error = 1.0 - norm_r
    correction = np.concatenate([qr * (K_quat * quat_error), np.zeros(4)])

    # Build H+ for real and dual
    def H_plus(q):
        return np.array([
            [q[0], -q[1], -q[2], -q[3]],
            [q[1],  q[0], -q[3],  q[2]],
            [q[2],  q[3],  q[0], -q[1]],
            [q[3], -q[2],  q[1],  q[0]],
        ])

    H_r = H_plus(qr)
    H_d = H_plus(qd)
    zeros = np.zeros((4, 4))
    H_dual = np.block([
        [H_r, zeros],
        [H_d, H_r],
    ])

    omega_dq = np.array([
        0.0, twist[0], twist[1], twist[2],
        0.0, twist[3], twist[4], twist[5],
    ])

    return 0.5 * (H_dual @ omega_dq) + correction


def rk4_step_dq(dq, twist, ts):
    """RK4 integration step for dual quaternion kinematics only.

    Parameters
    ----------
    dq    : ndarray (8,)  – dual quaternion.
    twist : ndarray (6,)  – body twist [ωx, ωy, ωz, vx, vy, vz].
    ts    : float         – time step.

    Returns
    -------
    dq_next : ndarray (8,)
    """
    k1 = _dq_dot_numpy(dq, twist)
    k2 = _dq_dot_numpy(dq + 0.5 * ts * k1, twist)
    k3 = _dq_dot_numpy(dq + 0.5 * ts * k2, twist)
    k4 = _dq_dot_numpy(dq + ts * k3, twist)
    return dq + (ts / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def rk4_step_dq_full(x, u, ts, f_sys):
    """RK4 integration for the full 14-state dual-quaternion model.

    State x = [dq(8), twist(6)]  (14-dim)
    Control u = [T, τx, τy, τz]  (4-dim)

    Parameters
    ----------
    x     : ndarray (14,)  – full state.
    u     : ndarray (4,)   – control.
    ts    : float           – time step.
    f_sys : CasADi Function(x, u) → ẋ  (14-dim).

    Returns
    -------
    x_next : ndarray (14,)
    """
    k1 = np.array(f_sys(x, u)).flatten()
    k2 = np.array(f_sys(x + 0.5 * ts * k1, u)).flatten()
    k3 = np.array(f_sys(x + 0.5 * ts * k2, u)).flatten()
    k4 = np.array(f_sys(x + ts * k3, u)).flatten()
    return x + (ts / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
