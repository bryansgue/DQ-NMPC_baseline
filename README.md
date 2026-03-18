# NMPC & DQ-NMPC Baseline for Quadrotor UAV

[![Python](https://img.shields.io/badge/Python-3.10-green.svg)](https://www.python.org/)
[![acados](https://img.shields.io/badge/acados-v0.4.2-orange.svg)](https://docs.acados.org/)
[![CasADi](https://img.shields.io/badge/CasADi-3.6.7-red.svg)](https://web.casadi.org/)
[![ROS 2](https://img.shields.io/badge/ROS2-Humble-blue.svg)](https://docs.ros.org/en/humble/)

Two baseline controllers for 6-DOF quadrotor trajectory tracking using **acados** + **CasADi**:

| Controller | State | Representation | File |
|---|---|---|---|
| **NMPC** | ℝ¹³ `[p, v, q, ω]` | Unit quaternion | `NMPC_baseline.py` |
| **DQ-NMPC** | ℝ¹⁴ `[dq, twist]` | Dual quaternion (SE(3)) | `DQ_NMPC_baseline.py` |

Both run at **100 Hz** with SQP-RTI on a 0.5 s prediction horizon.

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
NMPC_baseline.py            ← Quaternion-based NMPC (13-state)
DQ_NMPC_baseline.py         ← Dual-quaternion NMPC  (14-state)
T_UAV_CBF_baseline.py       ← NMPC + Control Barrier Function
models/
  quadrotor_model.py        ← Quaternion dynamics (AcadosModel)
  dq_quadrotor_model.py     ← Dual-quaternion dynamics (AcadosModel)
ocp/
  nmpc_controller.py        ← OCP formulation (quaternion)
  dq_nmpc_controller.py     ← OCP formulation (dual quaternion)
utils/
  casadi_utils.py           ← CasADi helpers (quat)
  dq_casadi_utils.py        ← CasADi helpers (dual quat)
  numpy_utils.py            ← NumPy helpers
  dq_numpy_utils.py         ← NumPy helpers (dual quat)
  graficas.py               ← Plotting utilities
c_generated_code/           ← Auto-generated C solver (acados)
```

---

## Quick start

```bash
# Quaternion NMPC
python3 NMPC_baseline.py

# Dual-quaternion NMPC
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

### NMPC (quaternion)

- **State** `x ∈ ℝ¹³` = `[p(3), v(3), q(4), ω(3)]`
- **Cost** = position error + SO(3) log-map error + control effort
- **Weights** Q = diag(25,25,30), K = diag(12,12,12), R = diag(1,800,800,800)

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

### Solver settings (both controllers)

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
rm -rf c_generated_code/ acados_ocp_*.json __pycache__/
python3 NMPC_baseline.py   # or DQ_NMPC_baseline.py
```

**CasADi version mismatch** → `pip install casadi==3.6.7 --force-reinstall`


# DQ-NMPC_baseline
