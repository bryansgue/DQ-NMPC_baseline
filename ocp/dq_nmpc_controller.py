"""
DQ-NMPC formulation for the quadrotor UAV using **dual quaternions**.

Builds an AcadosOcp with:
  • External cost using dual-quaternion logarithmic error on SE(3)
  • Box constraints on controls  (thrust & torques)
  • Soft constraint on quaternion unit norm
  • SQP-RTI solver with FULL_CONDENSING_HPIPM

State  x ∈ ℝ¹⁴ = [dq(8), twist(6)]
Control u ∈ ℝ⁴  = [T, τx, τy, τz]

Cost structure:
    ℓ(x, u) = log(Q_err)ᵀ · Q_log · log(Q_err)  +  uᵀ · R · u
where:
    Q_err = Q_d* ⊗ Q     (error dual quaternion)
    log(Q_err) ∈ ℝ⁶      (Lie algebra se(3) → rotation + translation)
"""

import numpy as np
import casadi as ca
from acados_template import AcadosOcp, AcadosOcpSolver

from models.dq_quadrotor_model import f_dq_system_model
from utils.dq_casadi_utils import (
    dq_error_casadi,
    ln_dual_casadi,
    dq_get_quaternion_casadi,
    rotation_expr,
)


# ──────────────────────────────────────────────────────────────────────────────
#  Default cost weights
# ──────────────────────────────────────────────────────────────────────────────

# Logarithmic error weights  [φ_x, φ_y, φ_z, ρ_x, ρ_y, ρ_z]
#   φ = rotational error,  ρ = translational error
DEFAULT_Q_LOG = [12, 12, 12,    # orientation (so(3))
                 25, 25, 30]    # translation (ℝ³)

# Control effort weights  [T, τx, τy, τz]
DEFAULT_R = [0.1, 500, 500, 500]


# ──────────────────────────────────────────────────────────────────────────────
#  Default actuation limits
# ──────────────────────────────────────────────────────────────────────────────

G = 9.81
DEFAULT_T_MAX   = 3 * G     # [N]
DEFAULT_T_MIN   = 0.0       # [N]
DEFAULT_TAU_MAX = 0.1      # [N·m]


# ──────────────────────────────────────────────────────────────────────────────
#  OCP builder
# ──────────────────────────────────────────────────────────────────────────────

def create_dq_ocp_description(
    x0,
    N_horizon,
    t_horizon,
) -> AcadosOcp:
    """Create the acados OCP description for the DQ-NMPC.

    Parameters
    ----------
    x0        : ndarray (14,)  – initial state [dq(8), twist(6)]
    N_horizon : int            – prediction steps
    t_horizon : float          – prediction time [s]

    Returns
    -------
    ocp : AcadosOcp
    """
    ocp = AcadosOcp()

    model, f_system, f_x, g_x, constraint = f_dq_system_model()
    ocp.model = model

    nx = model.x.size()[0]       # 14
    nu = model.u.size()[0]       # 4
    np_param = model.p.size()[0] # 18

    # ── Horizon ───────────────────────────────────────────────────────────
    ocp.solver_options.N_horizon = N_horizon

    # ── Cost matrices ─────────────────────────────────────────────────────
    Q_log = ca.MX(np.diag(DEFAULT_Q_LOG))   # 6×6 for se(3)
    R_mat = ca.MX(np.diag(DEFAULT_R))       # 4×4 for controls

    # ── External cost ─────────────────────────────────────────────────────
    ocp.parameter_values = np.zeros(np_param)
    ocp.cost.cost_type   = "EXTERNAL"
    ocp.cost.cost_type_e = "EXTERNAL"

    # Error dual quaternion: Q_err = Q_d* ⊗ Q
    dq_actual  = model.x[0:8]
    dq_desired = model.p[0:8]
    dq_err = dq_error_casadi(dq_desired, dq_actual)

    # Logarithmic map → ℝ⁶ = [φ(3), ρ(3)]
    log_err = ln_dual_casadi(dq_err)

    # Stage cost:  log(Q_err)ᵀ Q_log log(Q_err)  +  uᵀ R u
    ocp.model.cost_expr_ext_cost = (
        log_err.T @ Q_log @ log_err
        + model.u.T @ R_mat @ model.u
    )

    # Terminal cost: no control term
    ocp.model.cost_expr_ext_cost_e = (
        log_err.T @ Q_log @ log_err
    )

    # ── Control constraints (box) ─────────────────────────────────────────
    ocp.constraints.lbu = np.array([
        DEFAULT_T_MIN, -DEFAULT_TAU_MAX, -DEFAULT_TAU_MAX, -DEFAULT_TAU_MAX
    ])
    ocp.constraints.ubu = np.array([
        DEFAULT_T_MAX, DEFAULT_TAU_MAX, DEFAULT_TAU_MAX, DEFAULT_TAU_MAX
    ])
    ocp.constraints.idxbu = np.array([0, 1, 2, 3])

    # ── Initial state constraint ──────────────────────────────────────────
    ocp.constraints.x0 = x0

    # ── Quaternion unit-norm constraint (soft) ────────────────────────────
    ocp.model.con_h_expr = ca.vertcat(constraint.expr)
    nh = 1
    nsh = nh

    ocp.cost.zl = 100 * np.ones((nsh,))
    ocp.cost.Zl = 100 * np.ones((nsh,))
    ocp.cost.Zu = 100 * np.ones((nsh,))
    ocp.cost.zu = 100 * np.ones((nsh,))

    ocp.constraints.lh    = np.array([constraint.min])
    ocp.constraints.uh    = np.array([constraint.max])
    ocp.constraints.lsh   = np.zeros(nsh)
    ocp.constraints.ush   = np.zeros(nsh)
    ocp.constraints.idxsh = np.array(range(nsh))

    # ── Solver options ────────────────────────────────────────────────────
    ocp.solver_options.qp_solver        = "FULL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx   = "GAUSS_NEWTON"
    ocp.solver_options.regularize_method = "CONVEXIFY"
    ocp.solver_options.integrator_type  = "ERK"
    ocp.solver_options.nlp_solver_type  = "SQP_RTI"
    ocp.solver_options.tol              = 1e-4
    ocp.solver_options.tf               = t_horizon

    return ocp


# ──────────────────────────────────────────────────────────────────────────────
#  Solver factory
# ──────────────────────────────────────────────────────────────────────────────

def build_dq_ocp_solver(x0, N_prediction, t_prediction, use_cython=True):
    """Create, code-generate, compile and return an acados OCP solver.

    Parameters
    ----------
    x0            : ndarray (14,) – initial state [dq(8), twist(6)]
    N_prediction  : int
    t_prediction  : float  [s]
    use_cython    : bool   – compile Cython solver (faster calls)

    Returns
    -------
    acados_ocp_solver : AcadosOcpSolver
    ocp               : AcadosOcp
    model             : AcadosModel
    f_system          : casadi.Function
    """
    model, f_system, f_x, g_x, constraint = f_dq_system_model()
    ocp = create_dq_ocp_description(x0, N_prediction, t_prediction)

    solver_json = 'acados_ocp_' + model.name + '.json'

    if use_cython:
        AcadosOcpSolver.generate(ocp, json_file=solver_json)
        AcadosOcpSolver.build(ocp.code_export_directory, with_cython=True)
        acados_ocp_solver = AcadosOcpSolver.create_cython_solver(solver_json)
    else:
        acados_ocp_solver = AcadosOcpSolver(ocp, json_file=solver_json)

    return acados_ocp_solver, ocp, model, f_system
