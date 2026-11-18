from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ---------- what to plot ----------
final_path = Path(r"out\3dinversion_results_20\final_model.npz")
out_png = final_path.with_name("final_model_misfit.png")

d = np.load(final_path, allow_pickle=True)
dpred, dobs, std = d["dpred"], d["dobs"], d["std"]
freqs, rx_locs, stations = d["freqs"], d["rx_locs"], d["stations"]

nF, nRx, n_blocks = len(freqs), len(rx_locs), 8
assert dobs.size == nF * n_blocks * nRx, "Data size doesn't match nF * 8 * nRx"

order = np.argsort(freqs)
f_sorted = freqs[order]

# Blocks per frequency follow the data_vec ordering in the inversion script
components = {"xx": [6, 7], "xy": [4, 5], "yx": [2, 3], "yy": [0, 1]}

# ---------- misfit ----------
resid = ((dpred - dobs) / std).reshape(nF, n_blocks, nRx)
chi2 = resid ** 2                                  # (nF, 8, nRx)

rms_total = np.sqrt(chi2.mean())
rms_by_freq = np.sqrt(chi2.mean(axis=(1, 2)))      # (nF,)
rms_by_rx = np.sqrt(chi2.mean(axis=(0, 1)))        # (nRx,)
rms_freq_rx = np.sqrt(chi2.mean(axis=1))           # (nF, nRx)

print(f"Overall RMS = {rms_total:.3f}  (phi_d = {chi2.sum():.1f}, N = {chi2.size})")
for f, r in zip(f_sorted, rms_by_freq[order]):
    print(f"  {f:10.4f} Hz: RMS = {r:.3f}")

# ---------- plots ----------
fig, ax = plt.subplots(2, 2, figsize=(15, 10))

# (a) by frequency, total and per component
a = ax[0, 0]
a.semilogx(f_sorted, rms_by_freq[order], "k-o", lw=2, label="All")
for name, blk in components.items():
    r = np.sqrt(chi2[:, blk, :].mean(axis=(1, 2)))
    a.semilogx(f_sorted, r[order], "--o", ms=4, label=name)
a.axhline(1, color="r", ls=":", label="Target")
a.set(xlabel="Frequency (Hz)", ylabel="RMS normalized misfit", title="Misfit by frequency")
a.legend()
a.grid(alpha=0.3, which="both")

# (b) frequency x receiver heatmap
a = ax[0, 1]
im = a.pcolormesh(np.arange(nRx), np.arange(nF), rms_freq_rx[order], shading="nearest",
                  cmap="viridis", vmin=0, vmax=max(2, np.percentile(rms_freq_rx, 95)))
a.set_yticks(np.arange(nF))
a.set_yticklabels([f"{f:.4g}" for f in f_sorted])
a.set(xlabel="Receiver index", ylabel="Frequency (Hz)", title="RMS misfit, frequency vs receiver")
fig.colorbar(im, ax=a, label="RMS")

# (c) by receiver
a = ax[1, 0]
a.bar(np.arange(nRx), rms_by_rx, color="tab:blue")
a.axhline(1, color="r", ls=":")
step = max(1, nRx // 25)
a.set_xticks(np.arange(0, nRx, step))
a.set_xticklabels([str(s) for s in stations[::step]], rotation=90, fontsize=8)
a.set(xlabel="Station", ylabel="RMS normalized misfit", title="Misfit by receiver")
a.grid(alpha=0.3, axis="y")

# (d) map of RMS by receiver
a = ax[1, 1]
sc = a.scatter(rx_locs[:, 0], rx_locs[:, 1], c=rms_by_rx, s=60, cmap="viridis",
               edgecolor="k", lw=0.5, vmin=0, vmax=max(2, np.percentile(rms_by_rx, 95)))
a.set_aspect("equal")
a.set(xlabel="Easting (m)", ylabel="Northing (m)", title="Receiver RMS misfit map")
fig.colorbar(sc, ax=a, label="RMS")

plt.tight_layout()
plt.savefig(out_png, dpi=150)
plt.show()

df = int(len(dobs) / 7)
plt.scatter(dobs[0:df], std[0:df])
plt.axhline(0.075, color="r", ls=":", label='Floor')
plt.legend()
plt.xlabel("Data Observed")
plt.ylabel("Standard Deviation")
plt.title("Standard Deviation of High Frequency Data")
plt.show()