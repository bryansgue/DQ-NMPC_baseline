# DQ-NMPC Baseline for Quadrotor UAV

[![Python](https://img.shields.io/badge/Python-3.10-green.svg)](https://www.python.org/)
[![acados](https://img.shields.io/badge/acados-v0.4.2-orange.svg)](https://docs.acados.org/)
[![CasADi](https://img.shields.io/badge/CasADi-3.6.7-red.svg)](https://web.casadi.org/)
[![ROS 2](https://img.shields.io/badge/ROS2-Humble-blue.svg)](https://docs.ros.org/en/humble/)

Dual-quaternion Nonlinear Model Predictive Controller (DQ-NMPC) for 6-DOF quadrotor trajectory tracking using **acados** + **CasADi**.

- **State** `x ∈ ℝ¹⁴` = `[dq(8), twist(6)]` — full SE(3) pose as unit dual quaternion
- **Cost** — unified logarithmic error on se(3) with left Jacobian correction
- **100 Hz** real-time SQP-RTI on a 0.5 s prediction horizon

---

## Dependencies

| Package | Version | Notes |
|---|---|---|
| **Python** | 3.10 | Ubuntu 22.04 default |
| **ROS 2** | Humble | Only needed for hardware/ROS integration |
| **acados** | 0.4.2 | OCP solver + code generation |
| **CasADi** | 3.6.7 | Symbolic framework |
| **numpy** | ≥ 1.21 | |
| **matplotlib** | ≥ 3.5 | |

---

## Installation

### 1 · acados

```bash
git clone https://github.com/acados/acados.git ~/acados
cd ~/acados && git submodule update --recursive --init
mkdir build && cd build
cmake -DACADOS_WITH_QPOASES=ON -DACADOS_WITH_HPIPM=ON ..
make -j$(nproc) && sudo make install

# Add to ~/.bashrc
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$ACADOS_SOURCE_DIR/lib"

pip install -e $ACADOS_SOURCE_DIR/interfaces/acados_template
```

### 2 · Python packages

```bash
pip install casadi==3.6.7 numpy matplotlib scipy
```

### 3 · Clone this repo

```bash
git clone https://github.com/bryansgue/NMPC_baseline.git
cd NMPC_baseline
```

---

## Project structure

```
DQ_NMPC_baseline.py         ← Main simulation loop (14-state DQ-NMPC)
models/
  dq_quadrotor_model.py     ← Dual-quaternion dynamics (AcadosModel, 14 states)
ocp/
  dq_nmpc_controller.py     ← OCP formulation (se(3) log cost + acados solver)
utils/
  dq_casadi_utils.py        ← CasADi symbolic DQ ops, log map, left Jacobian
  dq_numpy_utils.py         ← NumPy DQ helpers (RK4, conversions)
  graficas.py               ← Plotting utilities
c_generated_code/           ← Auto-generated C solver (acados)
```

---

## Quick start

```bash
python3 DQ_NMPC_baseline.py
```

On the first run acados generates and compiles C code (≈ 30 s).
Subsequent runs reuse the compiled solver.

**Expected output:**
```
[CONFIG]  frec=100 Hz  |  t_s=10.00 ms  |  t_prediction=0.5 s  |  N_prediction=50 steps
Ready!!!
[k=0000]  solver= 3.52 ms  |  loop= 10.05 ms  |   99.5 Hz
...
╔══════════════════════════════════════════════════════════════════╗
║              DQ-NMPC TIMING STATISTICS                         ║
╠══════════════════════════════════════════════════════════════════╣
║  [Solver]  mean= 3.49  max= 6.89  std=0.35  ms                 ║
║  [Loop  ]  mean=10.08  max=10.92  std=0.04  ms                 ║
║  Freq real :  99.2 Hz                                          ║
╚══════════════════════════════════════════════════════════════════╝
```

Generated figures are saved as `1_dq_pose.png`, `2_dq_control_actions.png`, etc.

---

## Controller overview

### DQ-NMPC (dual quaternion)

- **State** `x ∈ ℝ¹⁴` = `[dq(8), twist(6)]` where `dq ∈ SE(3)`
- **Cost** = unified SE(3) logarithmic error `log(Q_err)ᵀ Q_log log(Q_err)` + control effort
  - `Q_log` = diag(12,12,12, 25,25,30) for `[φ(rotation), ρ(translation)]`
- Soft unit-norm constraint on rotation quaternion

### Quadrotor parameters

| Symbol | Value | Unit |
|---|---|---|
| m | 1.0 | kg |
| J_xx | 0.00305587 | kg·m² |
| J_yy | 0.00159695 | kg·m² |
| J_zz | 0.00159687 | kg·m² |
| g | 9.81 | m/s² |

### Solver settings

| Setting | Value |
|---|---|
| Method | SQP-RTI |
| QP solver | FULL_CONDENSING_HPIPM |
| Hessian | Gauss-Newton |
| Integrator | ERK4 |
| Frequency | 100 Hz |
| Horizon | 0.5 s / 50 steps |

---

## Troubleshooting

**Solver time > 10 ms** → reduce `t_prediction` (e.g. `0.3`) or switch to `PARTIAL_CONDENSING_HPIPM`.

**Regenerate C code:**
```bash
rm -rf c_generated_code/ acados_ocp_*.json
python3 DQ_NMPC_baseline.py
```

**CasADi version mismatch** → `pip install casadi==3.6.7 --force-reinstall`
