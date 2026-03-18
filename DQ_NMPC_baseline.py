"""
DQ_NMPC_baseline.py  –  Dual-Quaternion NMPC for quadrotor trajectory tracking.

This is the dual-quaternion version of NMPC_baseline.py.
The state is represented using unit dual quaternions on SE(3):

    State  x ∈ ℝ¹⁴ = [dq(8), twist(6)]
        dq    = [qr_w, qr_x, qr_y, qr_z, qd_w, qd_x, qd_y, qd_z]
        twist = [ωx, ωy, ωz, vx, vy, vz]  (body angular + body linear)

    Control u ∈ ℝ⁴ = [T, τx, τy, τz]

The cost uses the logarithmic map on SE(3):
    log(Q_err) = [φ, ρ] ∈ se(3) ≅ ℝ⁶
which unifies position + orientation tracking in a single geometric metric.

Modules:
    utils/dq_casadi_utils.py  → DQ symbolic operations (CasADi)
    utils/dq_numpy_utils.py   → DQ numerical operations (NumPy)
    models/dq_quadrotor_model.py → DQ quadrotor dynamics
    ocp/dq_nmpc_controller.py    → DQ-NMPC formulation & solver
    utils/graficas.py             → Plotting (reused from baseline)
"""

import numpy as np
import time
import time as time_module

# ── Project modules ──────────────────────────────────────────────────────────
from utils.dq_numpy_utils import (
    euler_to_quaternion,
    dq_from_pose_numpy,
    dq_get_position_numpy,
    dq_get_quaternion_numpy,
    dq_get_translation_numpy,
    quat_rotate_numpy,
    rk4_step_dq_full,
)
from utils.dq_casadi_utils import (
    build_dq_extraction_functions,
    build_dq_from_pose_function,
)
from models.dq_quadrotor_model import f_dq_system_model
from ocp.dq_nmpc_controller import build_dq_ocp_solver
from utils.graficas import (
    plot_pose, plot_error, plot_time, plot_control,
    plot_vel_lineal, plot_vel_angular, plot_timing,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper functions
# ═══════════════════════════════════════════════════════════════════════════════

def send_velocity_control(u, vel_pub=None, vel_msg=None):
    """Send control command (placeholder for ROS / hardware interface)."""
    return None


def send_full_state_to_sim(state_vector):
    """Publish full state to simulator (placeholder)."""
    pass


def publish_matrix(matrix_data, topic_name='/Prediction'):
    """Publish prediction matrix (placeholder)."""
    pass


def state14_to_standard13(x14):
    """Convert 14-dim DQ state to standard 13-dim state for plotting.

    DQ state:  [dq(8), twist(6)]
    Std state: [px, py, pz, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz]

    The body-frame linear velocity is rotated to inertial frame for comparison.
    """
    dq = x14[0:8]
    twist = x14[8:14]

    pos  = dq_get_position_numpy(dq)       # [px, py, pz]
    quat = dq_get_quaternion_numpy(dq)      # [qw, qx, qy, qz]
    w_body = twist[0:3]                      # [ωx, ωy, ωz]
    v_body = twist[3:6]                      # [vx, vy, vz] in body frame

    # Rotate body velocity to inertial frame
    v_inertial = quat_rotate_numpy(quat, v_body)

    return np.concatenate([pos, v_inertial, quat, w_body])


def print_state_dq(state_vector):
    """Pretty-print the 14-element DQ state vector."""
    headers_dq = ["qr_w", "qr_x", "qr_y", "qr_z",
                  "qd_w", "qd_x", "qd_y", "qd_z",
                  "wx", "wy", "wz", "vx", "vy", "vz"]
    if len(state_vector) != len(headers_dq):
        raise ValueError(
            f"State has {len(state_vector)} elements, expected {len(headers_dq)}."
        )
    max_len = max(len(h) for h in headers_dq)
    for h, v in zip(headers_dq, state_vector):
        print(f"{h.ljust(max_len)}: {v:.4f}")
    print()


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Timing configuration ─────────────────────────────────────────────
    t_final = 30                                       # [s]
    frec = 100                                         # [Hz]
    t_s = 1 / frec                                     # [s]
    t_prediction = 0.5                                 # [s]
    N_prediction = int(round(t_prediction / t_s))      # auto
    print(f"[CONFIG]  frec={frec} Hz  |  t_s={t_s*1e3:.2f} ms  "
          f"|  t_prediction={t_prediction} s  |  N_prediction={N_prediction} steps")

    # ── Time vector ──────────────────────────────────────────────────────
    t = np.arange(0, t_final + t_s, t_s)
    N_sim = t.shape[0] - N_prediction

    # ── Storage vectors ──────────────────────────────────────────────────
    delta_t   = np.zeros((1, N_sim), dtype=np.double)
    t_sample  = t_s * np.ones((1, N_sim), dtype=np.double)
    t_solver  = np.zeros((1, N_sim), dtype=np.double)
    t_loop    = np.zeros((1, N_sim), dtype=np.double)

    # ── Initial pose ─────────────────────────────────────────────────────
    init_pos  = np.array([1.0, 1.0, 1.0])
    init_quat = np.array([1.0, 0.0, 0.0, 0.0])   # identity rotation
    init_twist = np.zeros(6)                         # zero velocity

    init_dq = dq_from_pose_numpy(init_quat, init_pos)

    # ── State storage (14-dim: dq + twist) ───────────────────────────────
    x = np.zeros((14, N_sim + 1), dtype=np.double)
    x[0:8, 0]  = init_dq
    x[8:14, 0] = init_twist

    # Also store in standard 13-dim format for plotting
    x_std = np.zeros((13, N_sim + 1), dtype=np.double)
    x_std[:, 0] = state14_to_standard13(x[:, 0])

    # ── Desired trajectory (Lissajous) ───────────────────────────────────
    value = 15
    xd  = lambda t: 4 * np.sin(value * 0.04 * t) + 3
    yd  = lambda t: 4 * np.sin(value * 0.08 * t)
    zd  = lambda t: 2 * np.sin(value * 0.08 * t) + 6
    xdp = lambda t: 4 * value * 0.04 * np.cos(value * 0.04 * t)
    ydp = lambda t: 4 * value * 0.08 * np.cos(value * 0.08 * t)
    zdp = lambda t: 2 * value * 0.08 * np.cos(value * 0.08 * t)

    hxd  = xd(t);   hyd  = yd(t);   hzd  = zd(t)
    hxdp = xdp(t);  hydp = ydp(t);  hzdp = zdp(t)

    psid  = np.arctan2(hydp, hxdp)
    psidp = np.gradient(psid, t_s)

    # Desired quaternion from yaw
    quatd = np.zeros((4, t.shape[0]), dtype=np.double)
    for i in range(t.shape[0]):
        quatd[:, i] = euler_to_quaternion(0, 0, psid[i])

    # Hemisphere correction for desired quaternions
    for i in range(1, t.shape[0]):
        if np.dot(quatd[:, i], quatd[:, i-1]) < 0:
            quatd[:, i] = -quatd[:, i]

    # ── Build desired dual quaternions for each time step ────────────────
    dqd = np.zeros((8, t.shape[0]), dtype=np.double)
    for i in range(t.shape[0]):
        pos_d = np.array([hxd[i], hyd[i], hzd[i]])
        dqd[:, i] = dq_from_pose_numpy(quatd[:, i], pos_d)

    # Hemisphere correction for desired dual quaternions
    for i in range(1, t.shape[0]):
        if np.dot(dqd[0:4, i], dqd[0:4, i-1]) < 0:
            dqd[:, i] = -dqd[:, i]

    # ── Reference signal (18-dim: dq_d(8) + twist_d(6) + u_d(4)) ────────
    xref = np.zeros((18, t.shape[0]), dtype=np.double)
    xref[0:8, :]  = dqd                    # desired dual quaternion
    # twist_d = [0,0,0, vx_d, vy_d, vz_d] = zeros for tracking
    # u_d = [0, 0, 0, 0] = zeros (no feedforward)
    # (already initialized to zeros)

    # ── Also build xref in standard 13-dim format for plotting ───────────
    xref_std = np.zeros((17, t.shape[0]), dtype=np.double)
    xref_std[0, :]  = hxd
    xref_std[1, :]  = hyd
    xref_std[2, :]  = hzd
    xref_std[6, :]  = quatd[0, :]
    xref_std[7, :]  = quatd[1, :]
    xref_std[8, :]  = quatd[2, :]
    xref_std[9, :]  = quatd[3, :]

    # ── Control storage ──────────────────────────────────────────────────
    u_control = np.zeros((4, N_sim), dtype=np.double)

    # ── Build solver ─────────────────────────────────────────────────────
    acados_ocp_solver, ocp, model, f = build_dq_ocp_solver(
        x[:, 0], N_prediction, t_prediction, use_cython=True
    )

    nx = model.x.size()[0]    # 14
    nu = model.u.size()[0]    # 4

    simX = np.ndarray((nx, N_prediction + 1))
    simU = np.ndarray((nu, N_prediction))

    # Warm-start
    for stage in range(N_prediction + 1):
        acados_ocp_solver.set(stage, "x", x[:, 0])
    for stage in range(N_prediction):
        acados_ocp_solver.set(stage, "u", np.zeros((nu,)))

    # ══════════════════════════════════════════════════════════════════════
    #  Control loop
    # ══════════════════════════════════════════════════════════════════════
    print("Ready!!!")

    for k in range(N_sim):
        tic = time.time()

        # ── Set initial state ────────────────────────────────────────────
        acados_ocp_solver.set(0, "lbx", x[:, k])
        acados_ocp_solver.set(0, "ubx", x[:, k])

        # ── Set references ───────────────────────────────────────────────
        for j in range(N_prediction):
            acados_ocp_solver.set(j, "p", xref[:, k + j])
        acados_ocp_solver.set(N_prediction, "p", xref[:, k + N_prediction])

        # ── Read predicted trajectory ────────────────────────────────────
        for i in range(N_prediction):
            simX[:, i] = acados_ocp_solver.get(i, "x")
            simU[:, i] = acados_ocp_solver.get(i, "u")
        simX[:, N_prediction] = acados_ocp_solver.get(N_prediction, "x")

        # Publish predictions (extract position from DQ for visualization)
        pred_pos = np.zeros((3, N_prediction))
        for i in range(N_prediction):
            pred_pos[:, i] = dq_get_position_numpy(simX[0:8, i])
        publish_matrix(pred_pos, '/Prediction')
        publish_matrix(xref_std[0:3, 0:500:5], '/task_desired')

        u_control[:, k] = simU[:, 0]

        # ── Solve ────────────────────────────────────────────────────────
        tic_solver = time.time()
        status = acados_ocp_solver.solve()
        t_solver[:, k] = time.time() - tic_solver

        # ── Get optimal control ──────────────────────────────────────────
        u_control[:, k] = acados_ocp_solver.get(0, "u")
        send_velocity_control(u_control[:, k])

        # ── System evolution (RK4 with 14-dim state) ─────────────────────
        x[:, k + 1] = rk4_step_dq_full(x[:, k], u_control[:, k], t_s, f)

        # Normalize quaternion part to prevent numerical drift
        qr_norm = np.linalg.norm(x[0:4, k + 1])
        if qr_norm > 1e-8:
            x[0:4, k + 1] /= qr_norm
            # Also fix dual part to maintain constraint: dot(qr, qd) = 0
            dot_rd = np.dot(x[0:4, k+1], x[4:8, k+1])
            x[4:8, k+1] -= dot_rd * x[0:4, k+1]

        # Convert to standard 13-dim for plotting
        x_std[:, k + 1] = state14_to_standard13(x[:, k + 1])

        send_full_state_to_sim(x[:, k + 1])

        # ── Rate control ─────────────────────────────────────────────────
        elapsed = time.time() - tic
        remaining = t_s - elapsed
        if remaining > 0:
            time_module.sleep(remaining)

        t_loop[:, k] = time.time() - tic
        delta_t[:, k] = t_loop[:, k]
        overrun = " ⚠ OVERRUN" if elapsed > t_s else ""
        print(f"[k={k:04d}]  solver={t_solver[0,k]*1e3:5.2f} ms  "
              f"|  loop={t_loop[0,k]*1e3:6.2f} ms  |  "
              f"{1/t_loop[0,k]:5.1f} Hz{overrun}")

    # ══════════════════════════════════════════════════════════════════════
    #  Post-processing
    # ══════════════════════════════════════════════════════════════════════
    send_velocity_control([0, 0, 0, 0])

    print("Generating figures...")
    fig1 = plot_pose(x_std, xref_std, t)
    fig1.savefig("1_dq_pose.png");   print("✓ Saved 1_dq_pose.png")

    fig3 = plot_vel_lineal(x_std[3:6, :], t)
    fig3.savefig("3_dq_vel_lineal.png");  print("✓ Saved 3_dq_vel_lineal.png")

    fig4 = plot_vel_angular(x_std[10:13, :], t)
    fig4.savefig("4_dq_vel_angular.png"); print("✓ Saved 4_dq_vel_angular.png")

    fig2 = plot_control(u_control, t)
    fig2.savefig("2_dq_control_actions.png"); print("✓ Saved 2_dq_control_actions.png")

    fig6 = plot_timing(t_solver, t_loop, t_sample, t)
    fig6.savefig("6_dq_timing.png"); print("✓ Saved 6_dq_timing.png")

    # ── Timing statistics ────────────────────────────────────────────────
    s_ms = t_solver[0, :] * 1e3
    l_ms = t_loop[0, :]   * 1e3
    ts_ms = t_s * 1e3
    n_overrun = int(np.sum(l_ms > ts_ms * 1.05))

    print("\n╔══════════════════════════════════════════════════════════════════╗")
    print(  "║              DQ-NMPC TIMING STATISTICS                         ║")
    print(  "╠══════════════════════════════════════════════════════════════════╣")
    print(f"║  Nominal t_s = {ts_ms:5.2f} ms  ({frec:.0f} Hz)                              ║")
    print(  "╠══════════════════════════════════════════════════════════════════╣")
    print(f"║  [Solver]  mean={np.mean(s_ms):5.2f}  max={np.max(s_ms):5.2f}  std={np.std(s_ms):4.2f}  ms     ║")
    print(f"║  [Loop  ]  mean={np.mean(l_ms):5.2f}  max={np.max(l_ms):5.2f}  std={np.std(l_ms):4.2f}  ms     ║")
    print(f"║  Freq real : {1000/np.mean(l_ms):5.1f} Hz                                  ║")
    print(f"║  Overruns  : {n_overrun:4d} / {len(l_ms)} iters ({n_overrun/len(l_ms)*100:.1f} %)                 ║")
    print(  "╚══════════════════════════════════════════════════════════════════╝\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted by user")
        send_velocity_control([0, 0, 0, 0])
    except Exception as e:
        print(f"\nError during execution: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        import traceback
        traceback.print_exc()
    else:
        print("Complete Execution")
