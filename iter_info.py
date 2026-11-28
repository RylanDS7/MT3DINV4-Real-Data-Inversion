import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 3dinv 25 data 
final_path = Path(r"out\3dinversion_results_25")

# Columns: iter, beta, phi_d, phi_m, f, |proj(x-g)-x|, LS, iter_CG, CG rel resid, CG abs resid
data = np.array([
    [0,  9.09e-04, 2.40e+05, 0.00e+00, 2.40e+05, np.nan,    np.nan, 0, np.inf,    np.inf],
    [1,  9.09e-04, 6.48e+04, 2.53e+04, 6.48e+04, 1.29e+04,  0, 5, 1.47e-01, 1.90e+03],
    [2,  9.09e-04, 3.04e+04, 1.46e+05, 3.05e+04, 2.91e+03,  0, 5, 3.30e-01, 9.60e+02],
    [3,  4.54e-04, 2.27e+04, 2.64e+05, 2.28e+04, 9.29e+02,  0, 5, 5.47e-01, 5.08e+02],
    [4,  4.54e-04, 2.02e+04, 2.81e+05, 2.03e+04, 6.90e+02,  0, 5, 6.62e-01, 4.57e+02],
    [5,  2.27e-04, 1.77e+04, 3.90e+05, 1.78e+04, 4.67e+02,  0, 5, 1.21e+00, 5.66e+02],
    [6,  2.27e-04, 1.64e+04, 3.86e+05, 1.65e+04, 6.57e+02,  0, 5, 5.81e-01, 3.82e+02],
    [7,  1.14e-04, 1.57e+04, 4.20e+05, 1.58e+04, 3.89e+02,  0, 5, 1.09e+00, 4.25e+02],
    [8,  1.14e-04, 1.49e+04, 4.50e+05, 1.49e+04, 4.62e+02,  0, 5, 8.66e-01, 4.00e+02],
    [9,  5.68e-05, 1.37e+04, 5.47e+05, 1.37e+04, 4.23e+02,  0, 5, 9.91e-01, 4.19e+02],
    [10, 5.68e-05, 1.29e+04, 5.89e+05, 1.29e+04, 5.13e+02,  0, 5, 6.29e-01, 3.23e+02],
    [11, 2.84e-05, 1.26e+04, 6.40e+05, 1.26e+04, 3.50e+02,  0, 5, 8.87e-01, 3.10e+02],
    [12, 2.84e-05, 1.23e+04, 6.80e+05, 1.23e+04, 3.25e+02,  0, 5, 9.71e-01, 3.15e+02],
    [13, 1.42e-05, 1.20e+04, 7.28e+05, 1.20e+04, 3.26e+02,  0, 5, 1.08e+00, 3.52e+02],
    [14, 1.42e-05, 1.17e+04, 7.67e+05, 1.17e+04, 3.77e+02,  0, 5, 7.64e-01, 2.88e+02],
    [15, 7.10e-06, 1.12e+04, 8.46e+05, 1.12e+04, 2.96e+02,  0, 5, 1.48e+00, 4.39e+02],
])

iters = data[:, 0].astype(int)
beta  = data[:, 1]
phi_d = data[:, 2]
phi_m = data[:, 3]
f     = data[:, 4]
proj  = data[:, 5]

# Iterations where BFGS was skipped
skip_bfgs = [2, 3, 5]

# ---------------- Plots ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 6))


# 1. Convergence of phi_d and phi_m per iteration
ax = axes[0]
ax.semilogy(iters, phi_d, "-o", label=r"$\phi_d$")
ax.semilogy(iters[1:], phi_m[1:], "-s", label=r"$\phi_m$")
ax.set_xlabel("Iteration"); ax.set_ylabel("Value")
ax.set_title("Misfit and model norm vs iteration")
ax.legend(); ax.grid(True, which="both", alpha=0.3)

# 2. beta schedule and projected gradient norm
ax = axes[1]
l1, = ax.semilogy(iters, beta, "-o", color="C2", label=r"$\beta$")
ax.set_xlabel("Iteration"); ax.set_ylabel(r"$\beta$")
ax2 = ax.twinx()
l2, = ax2.semilogy(iters[1:], proj[1:], "-s", color="C3", label=r"$|proj(x-g)-x|$")
ax2.set_ylabel(r"$|proj(x-g)-x|$")
ax.set_title(r"$\beta$ cooling and projected gradient norm")
ax.legend(handles=[l1, l2], loc="best")
ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig(final_path / Path("inv_convergence.png"))
plt.show()

# ---------------- Save to .dat ----------------
header = "Iteration# trade_off_par phid_d phim total_obj_function"

out = np.column_stack([iters, beta, phi_d, phi_m, f])
outfile = final_path / Path("137_iters_info.dat")

np.savetxt(
    outfile,
    out,
    header=header,
    comments="",                       # no leading '#' so the header matches your format exactly
    fmt=["%d", "%.6e", "%.6e", "%.6e", "%.6e"],
    delimiter=" ",
)
