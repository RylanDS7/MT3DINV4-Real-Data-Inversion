# code by Rylan Stutters - github.com/RylanDS7

from simpeg import maps, data, optimization, regularization, inverse_problem, directives, inversion, data_misfit, utils
import discretize
import numpy as np
from pymatsolver import Pardiso
from simpeg.electromagnetics import natural_source as nsem
import matplotlib.pyplot as plt
from pathlib import Path
import utm
from mtpy import MTData
from mtpy.core.mt import MT
import time
import math

# stations2invert = np.arange(1130, 1184, 1)

# ==================================================
# Load data
# ==================================================

data_dir = 'profileData/'
directory_path = Path("./data_corrected")

# print(f"Stations to invert: {stations2invert}")
station_nums = []

# Build list of MT objects for selected stations
mt_objects = []
for file_path in directory_path.iterdir():
    if file_path.suffix.lower() != '.edi':
        continue
    station_num = int(file_path.stem[2:6])
    station_nums.append(station_num)
    # if station_num in stations2invert:
    mt_obj = MT()
    mt_obj.read(file_path)
    mt_obj.survey_metadata.id = 'survey'
    mt_obj.station = f'{station_num}'
    mt_obj.station_metadata.id = f'{station_num}'
    mt_obj.tf_id = f'{station_num}'
    mt_objects.append(mt_obj)

# Load into MTData
mtd = MTData()
mtd.add_station(mt_objects)
print(f"Number of stations loaded: {mtd.n_stations}")

mdf = mtd.to_dataframe()

rxData = {}
for rx in station_nums:
    sdf = mdf.loc[mdf['station'] == str(rx)]
    rxData[rx] = sdf


# ==================================================
# Get locations and freqs
# ==================================================

# freqs to use for 3d inversion
freqs2use = [8.0566, 23.439, 52.748, 99.634, 234.4, 433.64, 984.4099999999999]
peris2use = [1 / x for x in freqs2use]

for rx in list(rxData.values()):
    all_periods_match = all(
        any(math.isclose(p_use, p_rx, rel_tol=1e-5) for p_rx in rx["period"])
        for p_use in peris2use
    )
    print(all_periods_match)
    if not all_periods_match:
        rx_num = rx.iloc[0].station
        rxData.pop(int(rx_num))
        print(f"removed {rx_num}")

rx_locs = []
elevations = []

for rx in rxData.values():
    elevations.append(rx['elevation'].iloc[0])

for rx in rxData.values():
    east, north = utm.from_latlon(rx['latitude'].iloc[0], rx['longitude'].iloc[0])[:2]
    rx_locs.append([east, north, np.mean(elevations)])

rx_locs = np.array(rx_locs)


# ==================================================
# Setup mesh
# ==================================================

print("Building mesh")

x_center = rx_locs[:, 0].mean()
y_center = rx_locs[:, 1].mean()  

x_width = rx_locs[:, 0].max() - rx_locs[:, 0].min()
y_width = rx_locs[:, 1].max() - rx_locs[:, 1].min()

dx = 50 # base cell width
ncx = int((x_width + 1000) / dx) # number of core mesh cells
npad_x = 10  # number of padding cells
exp_x = 1.5 # expansion rate of padding cells

dy = 50 # base cell width
ncy = int((y_width + 1000) / dx) # number of core mesh cells
npad_y = 10 # number of padding cells
exp_y = 1.5 # expansion rate of padding cells

dz = 50 # base cell width
ncz = 60 # number of core mesh cells
npad_z = 10 # number of padding cells
exp_z = 1.5 # expansion rate of padding cells

hx = [(dx, npad_x, -exp_x), (dx, ncx), (dx, npad_x, exp_x)]
hy = [(dy, npad_y, -exp_y), (dy, ncy), (dx, npad_x, exp_x)]
hz = [(dz, npad_z, -exp_z), (dz, ncz)]
hx_cells = discretize.utils.unpack_widths(hx)
hy_cells = discretize.utils.unpack_widths(hy)     
hz_cells = discretize.utils.unpack_widths(hz)    

x0 = x_center - hx_cells.sum() / 2
y0 = y_center - hy_cells.sum() / 2
z0 = np.mean(elevations) - hz_cells.sum() + 100

mesh = discretize.TensorMesh([hx, hy, hz], origin=[x0, y0, z0])

active_cells = discretize.utils.mesh_utils.active_from_xyz(mesh, rx_locs)

# drape rxs to mesh surface
rx_locs = utils.shift_to_discrete_topography(mesh, rx_locs, active_cells)

print(f"Mesh has {mesh.n_cells} cells")

# Core region extents (ignoring padding cells), with a little buffer
core_xmin = x_center - x_width/2 - 100
core_xmax = x_center + x_width/2 + 100
core_ymin = y_center - y_width/2 - 100
core_ymax = y_center + y_width/2 + 100

z_target = np.mean(rx_locs[:, 2])
core_zmin = z_target - 300
core_zmax = z_target + 100

# Slice indices closest to receiver/core center
x_ind = np.argmin(np.abs(mesh.cell_centers_x - x_center))
y_ind = np.argmin(np.abs(mesh.cell_centers_y - y_center))
z_ind = np.argmin(np.abs(mesh.cell_centers_z - z_target))

fig, ax = plt.subplots(1, 3, figsize=(18, 5))

# --- X-slice (Y-Z plane) ---
mesh.plot_slice(active_cells, normal="X", ind=x_ind, ax=ax[0], grid=True,
                 pcolor_opts={"cmap": "Greys", "alpha": 0.3})
ax[0].scatter(rx_locs[:, 1], rx_locs[:, 2], c="red", s=15, zorder=5, label="Rx")
ax[0].set_xlim(core_ymin, core_ymax)
ax[0].set_ylim(core_zmin, core_zmax)
ax[0].set_title("X-slice (Y-Z, core zoom)")
ax[0].legend()

# --- Y-slice (X-Z plane) ---
mesh.plot_slice(active_cells, normal="Y", ind=y_ind, ax=ax[1], grid=True,
                 pcolor_opts={"cmap": "Greys", "alpha": 0.3})
ax[1].scatter(rx_locs[:, 0], rx_locs[:, 2], c="red", s=15, zorder=5, label="Rx")
ax[1].set_xlim(core_xmin, core_xmax)
ax[1].set_ylim(core_zmin, core_zmax)
ax[1].set_title("Y-slice (X-Z, core zoom)")
ax[1].legend()

# --- Z-slice (X-Y plane) ---
mesh.plot_slice(active_cells, normal="Z", ind=z_ind, ax=ax[2], grid=True,
                 pcolor_opts={"cmap": "Greys", "alpha": 0.3})
ax[2].scatter(rx_locs[:, 0], rx_locs[:, 1], c="red", s=15, zorder=5, label="Rx")
ax[2].set_xlim(core_xmin, core_xmax)
ax[2].set_ylim(core_ymin, core_ymax)
ax[2].set_title("Z-slice (X-Y, core zoom)")
ax[2].set_aspect("equal")
ax[2].legend()

plt.tight_layout()
plt.save("/scratch/rstutter/raglan_figs/mesh.png")


# ==================================================
# Setup SimPEG sources and rxs
# ==================================================

src_list = []

for f in freqs2use:
    rx_list = [
        nsem.receivers.Impedance(rx_locs, orientation="xx", component="real"),
        nsem.receivers.Impedance(rx_locs, orientation="xx", component="imag"),
        nsem.receivers.Impedance(rx_locs, orientation="xy", component="real"),
        nsem.receivers.Impedance(rx_locs, orientation="xy", component="imag"),
        nsem.receivers.Impedance(rx_locs, orientation="yx", component="real"),
        nsem.receivers.Impedance(rx_locs, orientation="yx", component="imag"),
        nsem.receivers.Impedance(rx_locs, orientation="yy", component="real"),
        nsem.receivers.Impedance(rx_locs, orientation="yy", component="imag"),
    ]

    src_list.append(nsem.sources.PlanewaveXYPrimary(rx_list, frequency=f))


# ==================================================
# Setup data objects
# ==================================================

_impUnitEDI2SI = 4 * np.pi * 1e-4

data_vec = []

for f in freqs2use:
    xx_real, xx_imag, xy_real, xy_imag, yx_real, yx_imag, yy_real, yy_imag = [], [], [], [], [], [], [], []
    for rx in rxData.values():
        freqData = rx.loc[np.isclose(rx['period'], f**-1, rtol=0.01)]
        Z = np.array([[freqData['z_xx'].values[0], freqData['z_xy'].values[0]],
                      [freqData['z_yx'].values[0], freqData['z_yy'].values[0]]]) * _impUnitEDI2SI
        xx_real.append(Z[0, 0].real)
        xx_imag.append(Z[0, 0].imag)
        xy_real.append(Z[0, 1].real)
        xy_imag.append(Z[0, 1].imag)
        yx_real.append(Z[1, 0].real)
        yx_imag.append(Z[1, 0].imag)
        yy_real.append(Z[1, 1].real)
        yy_imag.append(Z[1, 1].imag)
    data_vec.extend(yy_real)
    data_vec.extend(yy_imag)
    data_vec.extend(yx_real)
    data_vec.extend(yx_imag)
    data_vec.extend(xy_real)
    data_vec.extend(xy_imag)
    data_vec.extend(xx_real)
    data_vec.extend(xx_imag)

data_vec = np.array(data_vec)


# ==================================================
# Setup the SimPEG survey and simulation
# ==================================================

survey = nsem.Survey(src_list)
data_obj = data.Data(survey, data_vec)

actmap = maps.InjectActiveCells(
    mesh, active_cells=active_cells, value_inactive=np.log(1e-8)
)
expmap = maps.ExpMap()

sigma_background = 1/1000

m0 = (np.ones(mesh.nC) * np.log(sigma_background))[active_cells]
mapping = expmap * actmap

# model = np.ones(mesh.nC) * np.log(1e-8)
# model[active_cells] = np.log(sigma_background)

mesh_1d = discretize.TensorMesh([hz], origin=np.array([mesh.origin[-1]]))
model = 1e-8 * np.ones(mesh_1d.n_cells)
model[mesh_1d.cell_centers < z_target] = sigma_background

# create the simulation
sim = nsem.simulation.Simulation3DPrimarySecondary(
    mesh,
    survey=survey,
    sigmaMap=mapping,
    sigmaPrimary=model,
    solver=Pardiso,
)


# ==================================================
# Create the data misfits
# ==================================================

ii_percent = 0.1
ij_percent = 0.05

l = len(data_vec)
q1, q3 = l // 4, 3 * l // 4

data_obj.standard_deviation = np.concatenate([
    np.abs(data_vec[:q1]) * ii_percent,
    np.abs(data_vec[q1:q3]) * ij_percent,
    np.abs(data_vec[q3:]) * ii_percent,
])


########################
# Checking plots

# ---------- 1. Halfspace forward model ----------

d_half = sim.dpred(m0)
d_obs = np.asarray(data_vec)
std = np.asarray(data_obj.standard_deviation)

# ---------- 2. Sanity checks (printed) ----------
print(f"n data: obs={d_obs.size}, pred={d_half.size}, std={std.size}")
assert d_obs.size == d_half.size == std.size, "Data / simulation / uncertainty sizes disagree!"
print("NaNs   -> obs:", np.isnan(d_obs).sum(), " pred:", np.isnan(d_half).sum())
print("Zero std entries (will blow up the misfit):", (std == 0).sum())
print("dobs matches data_vec:", np.allclose(data_obj.dobs, d_obs))
print(f"obs  range: {d_obs.min():.3e} to {d_obs.max():.3e}")
print(f"pred range: {d_half.min():.3e} to {d_half.max():.3e}")
phi_d_half = np.sum(((d_half - d_obs) / std) ** 2)
print(f"Halfspace misfit: {phi_d_half:.3e}  (target ~ N = {d_obs.size})")

# ---------- 3. Plots ----------
idx = np.arange(d_obs.size)
l = d_obs.size
q1, q3 = l // 4, 3 * l // 4

fig, ax = plt.subplots(2, 2, figsize=(14, 9))

# (a) Observed vs predicted halfspace, scatter with 1:1 line and error bars
a = ax[0, 0]
a.errorbar(d_half, d_obs, yerr=std, fmt="o", ms=3, alpha=0.5, elinewidth=0.8, ecolor="gray")
lims = [min(d_half.min(), d_obs.min()), max(d_half.max(), d_obs.max())]
a.plot(lims, lims, "r--", label="1:1")
a.set_xlabel("Halfspace predicted")
a.set_ylabel("Observed")
a.set_title("Observed vs halfspace")
a.legend()
a.grid(alpha=0.3)

# (b) Data vector with uncertainty bars, overlaid with halfspace response
a = ax[0, 1]
a.errorbar(idx, d_obs, yerr=std, fmt=".", ms=4, elinewidth=0.8, ecolor="tab:blue",
           alpha=0.7, label="Observed ± std")
a.plot(idx, d_half, "r.", ms=3, alpha=0.7, label="Halfspace")
for q in (q1, q3):
    a.axvline(q, color="k", ls=":", lw=1)  # boundaries of the 10% / 5% / 10% uncertainty zones
a.set_xlabel("Data index")
a.set_ylabel("Data value")
a.set_title("Data vector with uncertainties (dotted = % zone edges)")
a.legend()
a.grid(alpha=0.3)

# (c) Same, log scale on magnitude (handy if data span orders of magnitude)
a = ax[1, 0]
a.errorbar(idx, np.abs(d_obs), yerr=std, fmt=".", ms=4, elinewidth=0.8,
           ecolor="tab:blue", alpha=0.7, label="|Observed| ± std")
a.plot(idx, np.abs(d_half), "r.", ms=3, alpha=0.7, label="|Halfspace|")
a.set_yscale("log")
for q in (q1, q3):
    a.axvline(q, color="k", ls=":", lw=1)
a.set_xlabel("Data index")
a.set_ylabel("|Data|")
a.set_title("Log magnitude")
a.legend()
a.grid(alpha=0.3, which="both")

# (d) Normalized residuals (should be O(1) if halfspace is a decent start; huge = suspect setup)
a = ax[1, 1]
resid = (d_obs - d_half) / std
a.plot(idx, resid, "k.", ms=3)
a.axhline(0, color="r")
a.axhline(1, color="r", ls="--", lw=0.8)
a.axhline(-1, color="r", ls="--", lw=0.8)
for q in (q1, q3):
    a.axvline(q, color="k", ls=":", lw=1)
a.set_xlabel("Data index")
a.set_ylabel("(obs − halfspace) / std")
a.set_title("Normalized residuals")
a.grid(alpha=0.3)

plt.tight_layout()
plt.save("/scratch/rstutter/raglan_figs/inversion_checks.png")

#############################

dmisfit = data_misfit.L2DataMisfit(data=data_obj, simulation=sim)

# Map for a regularization
regmap = maps.IdentityMap(nP=int(active_cells.sum()))

reg = regularization.WeightedLeastSquares(
    mesh,
    active_cells=active_cells,
    mapping=regmap,
    reference_model=m0,
)

# set alpha length scales
reg.alpha_s = 1e-9
reg.alpha_x = 1
reg.alpha_y = 1
reg.alpha_z = 1

opt = optimization.ProjectedGNCG(maxIter=25, upper=np.inf, lower=-np.inf)
invProb = inverse_problem.BaseInvProblem(dmisfit, reg, opt)

coolingFactor = 2
coolingRate = 2
beta0_ratio = 1e0

beta = directives.BetaSchedule(
    coolingFactor=coolingFactor, coolingRate=coolingRate
)
betaest = directives.BetaEstimate_ByEig(beta0_ratio=beta0_ratio)
target = directives.TargetMisfit()
save_model = directives.SaveOutputDictEveryIteration(on_disk=True, directory="/scratch/rstutter/raglan_models/")

directiveList = [betaest, beta, target, save_model]

inv = inversion.BaseInversion(invProb, directiveList=directiveList)
opt.remember('xc')

# ==================================================
# Run the inversion and save the results
# ==================================================

start_time = time.time()
minv = inv.run(m0)
end_time = time.time()
sim_time = end_time - start_time
print(f"Finished Inversion in {sim_time:.4f} seconds")

minv = inv.run(m0)
data_model = sim.dpred(minv)

save_mesh = mesh.serialize()

np.savez(
    "/scratch/rstutter/raglan_models/final_model.npz",
    model=minv,
    dpred=data_model,
    freqs=freqs2use,
    rx_locs=rx_locs,
    mesh=save_mesh,
    active_cells=active_cells
)
