"""
Quadrotor 6-DOF dynamic model using **dual quaternions**.

State  x ∈ ℝ¹⁴ = [dq(8), twist(6)]
    dq    = [qr_w, qr_x, qr_y, qr_z, qd_w, qd_x, qd_y, qd_z]
    twist = [ωx, ωy, ωz, vx, vy, vz]   (body-frame angular + body-frame linear)

Input  u ∈ ℝ⁴  = [T, τx, τy, τz]

The dual quaternion encodes both rotation and translation as a single
algebraic object on the Lie group SE(3):
    Q = q_rot + ε (1/2) t * q_rot

The kinematics are:
    Q̇ = (1/2) Q ⊗ Ξ
where Ξ = [0, ω] + ε [0, v]  is the body twist.

Returns an AcadosModel together with CasADi functions for
simulation (f_system) and control analysis (f_x, g_x).
"""

from acados_template import AcadosModel
from casadi import MX, vertcat, horzcat, Function, inv, substitute, jacobian, DM
import numpy as np

from utils.dq_casadi_utils import (
    dq_kinematics_casadi,
    dq_acceleration_casadi,
    dq_get_quaternion_casadi,
    rotation_expr,
)


# ──────────────────────────────────────────────────────────────────────────────
#  Physical parameters
# ──────────────────────────────────────────────────────────────────────────────

MASS = 1.0        # [kg]
G    = 9.81       # [m/s²]
JXX  = 0.00305587 # [kg·m²]
JYY  = 0.00159695
JZZ  = 0.00159687

# System parameter vector  [m, Jxx, Jyy, Jzz, g]
L_PARAMS = [MASS, JXX, JYY, JZZ, G]


# ──────────────────────────────────────────────────────────────────────────────
#  Model builder
# ──────────────────────────────────────────────────────────────────────────────

def f_dq_system_model():
    """Build the quadrotor CasADi / acados model using dual quaternions.

    State:   x ∈ ℝ¹⁴ = [dq(8), twist(6)]
    Control: u ∈ ℝ⁴  = [T, τx, τy, τz]

    Returns
    -------
    model    : AcadosModel   – ready for OCP formulation
    f_system : casadi.Function(x, u) → ẋ  – continuous dynamics (14-dim)
    f_x      : casadi.Function(x) → f₀(x) – drift (u = 0)
    g_x      : casadi.Function(x) → ∂f/∂u – input matrix
    constraint : SimpleNamespace – unit norm constraint on quaternion part
    """
    import casadi as ca
    model_name = 'DQ_Drone'

    # ── States ────────────────────────────────────────────────────────────
    # Dual quaternion (8)
    qr_w = MX.sym('qr_w'); qr_x = MX.sym('qr_x')
    qr_y = MX.sym('qr_y'); qr_z = MX.sym('qr_z')
    qd_w = MX.sym('qd_w'); qd_x = MX.sym('qd_x')
    qd_y = MX.sym('qd_y'); qd_z = MX.sym('qd_z')

    # Body twist (6): [ωx, ωy, ωz, vx, vy, vz]
    wx = MX.sym('wx'); wy = MX.sym('wy'); wz = MX.sym('wz')
    vx = MX.sym('vx'); vy = MX.sym('vy'); vz = MX.sym('vz')

    x = vertcat(qr_w, qr_x, qr_y, qr_z,
                qd_w, qd_x, qd_y, qd_z,
                wx, wy, wz, vx, vy, vz)

    dq    = x[0:8]
    twist = x[8:14]

    # ── Controls ──────────────────────────────────────────────────────────
    Tt   = MX.sym('Tt')
    tau1 = MX.sym('tau1'); tau2 = MX.sym('tau2'); tau3 = MX.sym('tau3')

    u = vertcat(Tt, tau1, tau2, tau3)

    # ── State derivative (implicit) ───────────────────────────────────────
    qr_w_d = MX.sym('qr_w_d'); qr_x_d = MX.sym('qr_x_d')
    qr_y_d = MX.sym('qr_y_d'); qr_z_d = MX.sym('qr_z_d')
    qd_w_d = MX.sym('qd_w_d'); qd_x_d = MX.sym('qd_x_d')
    qd_y_d = MX.sym('qd_y_d'); qd_z_d = MX.sym('qd_z_d')
    wx_d = MX.sym('wx_d'); wy_d = MX.sym('wy_d'); wz_d = MX.sym('wz_d')
    vx_d = MX.sym('vx_d'); vy_d = MX.sym('vy_d'); vz_d = MX.sym('vz_d')

    x_dot = vertcat(qr_w_d, qr_x_d, qr_y_d, qr_z_d,
                    qd_w_d, qd_x_d, qd_y_d, qd_z_d,
                    wx_d, wy_d, wz_d, vx_d, vy_d, vz_d)

    # ── Reference parameter vector (for external cost) ───────────────────
    # p = [dq_d(8), twist_d(6), u_d(4)]  → 18 parameters
    dq_d    = MX.sym('dq_d', 8)     # desired dual quaternion
    twist_d = MX.sym('twist_d', 6)  # desired body twist
    u_d     = MX.sym('u_d', 4)      # desired control

    p_param = vertcat(dq_d, twist_d, u_d)

    # ── Dynamics ──────────────────────────────────────────────────────────
    dq_dot    = dq_kinematics_casadi(dq, twist)
    twist_dot = dq_acceleration_casadi(dq, twist, u, L_PARAMS)

    f_expl = vertcat(dq_dot, twist_dot)

    # ── Unit norm constraint on rotation quaternion ──────────────────────
    constraint = ca.types.SimpleNamespace()
    norm_q = ca.norm_2(dq_get_quaternion_casadi(dq))
    constraint.norm = Function("norm", [x], [norm_q])
    constraint.expr = norm_q
    constraint.min = 1.0
    constraint.max = 1.0

    # ── Drift & input-matrix functions (for control analysis) ──────────
    u_zero = MX.zeros(u.shape[0], 1)
    f0_expr = substitute(f_expl, u, u_zero)

    f_x_func = Function('f0', [x], [f0_expr])
    g_x_func = Function('g', [x], [jacobian(f_expl, u)])

    f_system = Function('system', [x, u], [f_expl])

    # ── Acados model ─────────────────────────────────────────────────────
    f_impl = x_dot - f_expl

    model = AcadosModel()
    model.f_impl_expr = f_impl
    model.f_expl_expr = f_expl
    model.x    = x
    model.xdot = x_dot
    model.u    = u
    model.name = model_name
    model.p    = p_param

    return model, f_system, f_x_func, g_x_func, constraint
