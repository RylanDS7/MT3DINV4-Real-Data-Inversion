"""
Visualize a simpeg/discretize mesh + model in PyVista.

USAGE
-----
1. After your inversion run, save the mesh, active cells, and recovered model:

       import numpy as np, pickle
       np.save("active_cells.npy", active_cells)
       np.save("model_recovered.npy", minv_tetm)   # log-conductivity, active cells only
       with open("mesh.pkl", "wb") as f:
           pickle.dump(mesh, f)

   Or for UBC format (TensorMesh only):
       mesh.write_UBC("mesh.txt", models={"resistivity.txt": np.exp(-minv_tetm)})

2. Edit the CONFIG block below, then run:
       python visualize_model.py
"""

import numpy as np
import pickle
import pyvista as pv
import shapely
from shapely.geometry import MultiPoint
from discretize import TreeMesh, TensorMesh
from simpeg import utils
import discretize

inversion_dir = '3dinversion_results_25/'

with np.load(f'out/{inversion_dir}final_model.npz', allow_pickle=True) as data:
    model = data['model']
    dpred = data['dpred']
    freqs = data['freqs']
    rx_locs = data['rx_locs']
    mesh = data['mesh'].item()
    active_cells = data['active_cells']

mesh = discretize.TensorMesh.deserialize(mesh)

# output = np.load(f'out/3dinversion_results_13/InversionModel_2026-10-23-13-24_10.npz', allow_pickle=True)["arr_0"].item()
# model = output['m']

# ============================================================
# CONFIG — edit these paths and options
# ============================================================

# MESH_FILE        = "/Users/johnkuttai/Dropbox/JohnLindsey/mtsphere/mesh_octree_fine.txt"          # path to pickled discretize mesh
# ACTIVE_FILE      = "/Users/johnkuttai/Dropbox/JohnLindsey/mtsphere/active_octree_fine.npy"  # boolean array, shape (nC,)
# MODEL_FILE       = "/Users/johnkuttai/Dropbox/JohnLindsey/mtsphere/final_model_hfreq.npy"  # 1D array over *active* cells (log-sigma)
# MODEL_FILE       = "/Users/johnkuttai/Dropbox/JohnLindsey/mtsphere/3D_model_raglan_smooth_labels.npy" 

# Model transform applied before plotting.
# "log10_rho" : convert log-sigma  → log10-resistivity  (standard MT display)
# "sigma"     : convert log-sigma  → conductivity
# "log_sigma" : plot as-is (natural-log conductivity)
MODEL_TRANSFORM  = "sigma"

# Scalar bar label shown in the plot
SCALAR_LABEL     = "log10(Resistivity)\n[Ohm·m]"

# Value assigned to inactive (air/padding) cells — set to np.nan to hide them
INACTIVE_VALUE   = np.nan

# Color map
COLORMAP         = "turbo_r"

# Mesh cell edges on slices
SHOW_MESH_EDGES  = False       # draw cell edges on each slice
EDGE_COLOR       = "black"     # edge line colour
EDGE_OPACITY     = 0.4         # 0 = invisible, 1 = fully opaque
EDGE_LINE_WIDTH  = 0.5         # line width in screen pixels

# Scalar range for the colorbar — set to None for auto
SCALAR_RANGE     = (np.log10(1), np.log10(10000)) 

# 3-D volume rendering — show the full model (air/inactive cells excluded)
SHOW_3D_MODEL    = True   # set to True to render the 3-D volume in addition to slices
MODEL_3D_OPACITY = 0.7    # opacity of the 3-D volume (0 = transparent, 1 = opaque)
MODEL_3D_CUTOFF  = np.log10(250)    # only render cells whose scalar value is <= this cutoff;
                          # set to None to render all active cells

# -------------------------------------------------------
# SLICES  — add or remove entries freely.
#
# Each entry is a dict with:
#   "normal" : "x" | "y" | "z"
#   "origin" : coordinate value along that axis where the slice sits
#              (in the same units as the mesh, e.g. UTM metres)
#              Set to None to place the slice at the mesh centre.
# -------------------------------------------------------
SLICES = [
    # {"normal": "x", "origin": None},   # E–W vertical slice at mesh centre
    # {"normal": "y", "origin": None},   # N–S vertical slice at mesh centre
    {"normal": "z", "origin": 300},    # horizontal slice starting elevation (m)
]

# When True, any z-normal slice in SLICES becomes a slider-controlled
# interactive depth slice.  The first z-entry's origin sets the initial value.
DEPTH_SLICE_INTERACTIVE    = True

# When True, x- and y-normal slices become slider-controlled vertical slices.
# Easting slider appears on the left; Northing slider on the right.
VERTICAL_SLICE_INTERACTIVE = True

# -------------------------------------------------------
# RECEIVER OVERLAY — set to None to skip
# -------------------------------------------------------
RECEIVER_FILE        =  "/Users/johnkuttai/Dropbox/JohnLindsey/mcr_admm/L2-3d/mcr_locations.npy" # "/Users/johnkuttai/Dropbox/JohnLindsey/mtsphere/raglan_locations.npy"
RECEIVER_Z_DEFAULT   = 0.0        # elevation used when the array has only 2 columns
RECEIVER_COLOR       = "white"    # point colour (any PyVista/matplotlib colour string)
RECEIVER_POINT_SIZE  = 10         # point size in screen pixels
RECEIVER_LABEL       = None  # legend entry label (set to None to hide legend entry)

# -------------------------------------------------------
# CORE CLIPPING — clip the rendered volume to a concave-hull
# (alpha-shape) polygon enclosing the receiver locations, buffered
# outward by CORE_PADDING.  Cells whose centre falls outside the
# polygon, or outside the depth/height cutoffs, are not rendered.
# Requires RECEIVER_FILE to be set.
# -------------------------------------------------------
CLIP_TO_CORE       = True    # set to False to show the full mesh
CORE_HULL_RATIO    = 0.7     # 0.0 = tightest concave hull (alpha shape), 1.0 = convex hull
CORE_PADDING       = 250.0   # metres the polygon is buffered outward from the receiver hull
DEPTH_CUTOFF       = -1000.0 # minimum elevation to render (bottom clip); set to None for full depth
HEIGHT_CUTOFF      = 550    # maximum elevation to render (top clip);    set to None for full height
SHOW_CLIP_POLYGON  = True     # draw the clipping polygon outline for reference
CLIP_POLYGON_COLOR = "yellow"

# -------------------------------------------------------
# GAUSSIAN SMOOTHING — isotropic 3-D Gaussian smoothing applied
# to the model before polygon clipping.
# -------------------------------------------------------
SMOOTH             = False   # set to True to enable smoothing
SMOOTH_SIGMA       = 100.0   # Gaussian sigma in metres (isotropic, all directions)

# ============================================================
# LOAD MESH + MODEL
# ============================================================

print("[INFO] Loading active cells and model ...")
model_active = model

# create a core mesh
# active_core_cells, mesh_core = utils.meshutils.extract_core_mesh(mesh)

# ============================================================
# EXPAND MODEL TO FULL MESH
# ============================================================

model_full = np.full(mesh.nC, np.nan)
model_full[active_cells] = 1/np.exp(model_active)
print(np.mean(model_full[active_cells]))  # convert log-sigma → resistivity for plotting
model_full[~active_cells] = INACTIVE_VALUE
model_plot = np.log10(model_full)

# ============================================================
# GAUSSIAN SMOOTHING (before polygon clip)
# ============================================================

if SMOOTH:
    from scipy.spatial import cKDTree as _cKDTree
    _valid = np.isfinite(model_plot)
    n_valid = int(_valid.sum())
    print(f"[INFO] Applying Gaussian smoothing (sigma={SMOOTH_SIGMA} m, {n_valid} active cells) ...")
    _cutoff = 3.0 * SMOOTH_SIGMA
    _tree   = _cKDTree(mesh.cell_centers[_valid])   # 3-D
    _W      = _tree.sparse_distance_matrix(_tree, _cutoff, output_type='coo_matrix')
    _W.data = np.exp(-_W.data ** 2 / (2.0 * SMOOTH_SIGMA ** 2))
    _W_csr  = _W.tocsr()
    _v      = model_plot[_valid]
    model_plot[_valid] = _W_csr.dot(_v) / _W_csr.dot(np.ones(n_valid))
    print("[INFO] Smoothing done.")
# np.save("3D_model_raglan_smooth.npy", model_plot)
# ============================================================
# BUILD PyVista GRID
# ============================================================

print(f"[INFO] Mesh type: {type(mesh).__name__}  nC={mesh.nC}")

if isinstance(mesh, discretize.TensorMesh):
    # RectilinearGrid — fastest and most memory-efficient for tensor meshes
    grid = pv.RectilinearGrid(mesh.nodes_x, mesh.nodes_y, mesh.nodes_z)
    # PyVista RectilinearGrid cell ordering matches discretize's Fortran ordering
    grid.cell_data[SCALAR_LABEL] = model_plot

elif isinstance(mesh, discretize.TreeMesh):
    # Export via VTK — discretize's to_vtk() returns a pyvista-compatible object
    try:
        vtk_obj = mesh.to_vtk()
        # to_vtk returns a pyvista UnstructuredGrid
        grid = pv.wrap(vtk_obj)
        # Cell ordering for TreeMesh matches the model ordering directly
        grid.cell_data[SCALAR_LABEL] = model_plot
    except AttributeError:
        raise RuntimeError(
            "mesh.to_vtk() not available — upgrade discretize to >= 0.8 "
            "or use TensorMesh instead."
        )
else:
    raise TypeError(f"Unsupported mesh type: {type(mesh)}")

# ============================================================
# CLIP GRID TO CORE (receiver XY footprint)
# ============================================================

clip_polygon_rings = None  # filled in below when CLIP_TO_CORE is active; used for the overlay

if CLIP_TO_CORE and RECEIVER_FILE is not None:
    print(f"[INFO] Clipping grid to receiver polygon (concave hull, ratio={CORE_HULL_RATIO}) ...")
    _rx = rx_locs
    if _rx.ndim == 1:
        _rx = _rx.reshape(1, -1)
    _rx_xy = _rx[:, :2].astype(float)

    _hull = shapely.concave_hull(MultiPoint(_rx_xy), ratio=CORE_HULL_RATIO)
    _clip_polygon = _hull.buffer(CORE_PADDING)

    _polys = list(_clip_polygon.geoms) if _clip_polygon.geom_type == "MultiPolygon" else [_clip_polygon]
    clip_polygon_rings = [np.asarray(p.exterior.coords) for p in _polys]

    _z_min = float(DEPTH_CUTOFF)  if DEPTH_CUTOFF  is not None else float(grid.bounds[4])
    _z_max = float(HEIGHT_CUTOFF) if HEIGHT_CUTOFF is not None else float(grid.bounds[5])

    _centers = grid.cell_centers().points
    _inside_xy = shapely.contains_xy(_clip_polygon, _centers[:, 0], _centers[:, 1])
    _inside_z  = (_centers[:, 2] >= _z_min) & (_centers[:, 2] <= _z_max)
    grid = grid.extract_cells(_inside_xy & _inside_z)

    print(f"[INFO] Clip polygon area: {_clip_polygon.area:.0f} m^2  "
          f"Z=[{_z_min:.0f}, {_z_max:.0f}]  kept {grid.n_cells} cells")

# ============================================================
# COMPUTE SLICE ORIGINS
# ============================================================

mesh_center = np.array(mesh.origin) + np.array([mesh.h[0].sum(), mesh.h[1].sum(), mesh.h[2].sum()]) / 2
axis_to_index = {"x": 0, "y": 1, "z": 2}
axis_to_normal = {
    "x": [1, 0, 0],   # x-z slice rotated 45° about the vertical (z) axis
    "y": [0, 1, 0],  # y-z slice rotated 45° about the vertical (z) axis
    "z": [0, 0, 1],
}
# axis_to_normal = {
#     "x": [1, 0, 0],   # x-z slice rotated 45° about the vertical (z) axis
#     "y": [0, 1, 0],  # y-z slice rotated 45° about the vertical (z) axis
#     "z": [0, 0, 1],
# }

# ============================================================
# PLOT
# ============================================================

print("[INFO] Rendering ...")

plotter = pv.Plotter()

scalar_range = SCALAR_RANGE
if scalar_range is None:
    finite_vals = model_plot[np.isfinite(model_plot)]
    if len(finite_vals):
        scalar_range = (np.percentile(finite_vals, 2), np.percentile(finite_vals, 98))
    else:
        scalar_range = (0, 1)

sargs = dict(
    title=SCALAR_LABEL,
    title_font_size=14,
    label_font_size=12,
    n_labels=5,
    fmt="%.1f",
    vertical=True,
)

# 3-D volume (active cells only — NaN air cells are thresholded out)
# A slider at the top of the window controls the cutoff (log10 resistivity).
if SHOW_3D_MODEL:
    _vol_state = {"scalar_bar_added": False}

    def _update_volume(value):
        cutoff = float(value)
        grid_active = grid.threshold(
            value=cutoff, scalars=SCALAR_LABEL, method="lower"
        )  # keeps cells <= cutoff, drops NaN

        if grid_active.n_cells == 0:
            # nothing passes the cutoff: remove the volume actor if present
            plotter.remove_actor("_3d_model", render=False)
            return

        plotter.add_mesh(
            grid_active,
            name="_3d_model",               # same name -> replaces previous volume
            scalars=SCALAR_LABEL,
            cmap=COLORMAP,
            clim=scalar_range,              # keep colours fixed while sliding
            scalar_bar_args=sargs,
            show_scalar_bar=not _vol_state["scalar_bar_added"],
            show_edges=SHOW_MESH_EDGES,
            edge_color=EDGE_COLOR,
            edge_opacity=EDGE_OPACITY,
            line_width=EDGE_LINE_WIDTH,
            opacity=MODEL_3D_OPACITY,
            reset_camera=False,
        )
        _vol_state["scalar_bar_added"] = True

    _cutoff_init = (
        float(MODEL_3D_CUTOFF) if MODEL_3D_CUTOFF is not None
        else float(scalar_range[1])
    )

    plotter.add_slider_widget(
        _update_volume,
        rng=[float(scalar_range[0]), float(scalar_range[1])],
        value=_cutoff_init,
        title="3-D cutoff: log10(Resistivity) ≤",
        pointa=(0.1, 0.93),     # horizontal slider along the top
        pointb=(0.9, 0.93),
        fmt="%.2f",
        style="modern",
    )
    _update_volume(_cutoff_init)

x_slices = [s for s in SLICES if s["normal"].lower() == "x"]
y_slices = [s for s in SLICES if s["normal"].lower() == "y"]
z_slices = [s for s in SLICES if s["normal"].lower() == "z"]

_slice_mesh_kwargs = dict(
    scalars=SCALAR_LABEL,
    cmap=COLORMAP,
    clim=scalar_range,
    scalar_bar_args=sargs,
    show_scalar_bar=True,
    show_edges=SHOW_MESH_EDGES,
    edge_color=EDGE_COLOR,
    edge_opacity=EDGE_OPACITY,
    line_width=EDGE_LINE_WIDTH,
)

# --- Easting (x-normal) slice ---
if VERTICAL_SLICE_INTERACTIVE and x_slices:
    x_init = float(x_slices[0]["origin"]) if x_slices[0]["origin"] is not None else float(mesh_center[0])

    def _x_slice_cb(value):
        origin_pt = [float(value), float(mesh_center[1]), float(mesh_center[2])]
        slc = grid.slice(normal=axis_to_normal["x"], origin=origin_pt)
        plotter.add_mesh(slc, name="_x_vert_slice", **_slice_mesh_kwargs)

    plotter.add_slider_widget(
        _x_slice_cb,
        rng=[float(grid.bounds[0]), float(grid.bounds[1])],
        value=x_init,
        title="Easting (m)",
        pointa=(0.025, 0.1),
        pointb=(0.025, 0.9),
        fmt="%.0f",
    )
    _x_slice_cb(x_init)
else:
    for s in x_slices:
        origin_val = s["origin"] if s["origin"] is not None else float(mesh_center[0])
        origin_pt  = [float(origin_val), float(mesh_center[1]), float(mesh_center[2])]
        slc = grid.slice(normal=axis_to_normal["x"], origin=origin_pt)
        plotter.add_mesh(slc, **_slice_mesh_kwargs)

# --- Northing (y-normal) slice ---
if VERTICAL_SLICE_INTERACTIVE and y_slices:
    y_init = float(y_slices[0]["origin"]) if y_slices[0]["origin"] is not None else float(mesh_center[1])

    def _y_slice_cb(value):
        origin_pt = [float(mesh_center[0]), float(value), float(mesh_center[2])]
        slc = grid.slice(normal=axis_to_normal["y"], origin=origin_pt)
        plotter.add_mesh(slc, name="_y_vert_slice", **_slice_mesh_kwargs)

    plotter.add_slider_widget(
        _y_slice_cb,
        rng=[float(grid.bounds[2]), float(grid.bounds[3])],
        value=y_init,
        title="Northing (m)",
        pointa=(0.975, 0.1),
        pointb=(0.975, 0.9),
        fmt="%.0f",
    )
    _y_slice_cb(y_init)
else:
    for s in y_slices:
        origin_val = s["origin"] if s["origin"] is not None else float(mesh_center[1])
        origin_pt  = [float(mesh_center[0]), float(origin_val), float(mesh_center[2])]
        slc = grid.slice(normal=axis_to_normal["y"], origin=origin_pt)
        plotter.add_mesh(slc, **_slice_mesh_kwargs)

# --- Depth (z-normal) slice ---
if DEPTH_SLICE_INTERACTIVE and z_slices:
    z_init = float(z_slices[0]["origin"]) if z_slices[0]["origin"] is not None else float(mesh_center[2])

    def _depth_slice_cb(value):
        origin_pt = [float(mesh_center[0]), float(mesh_center[1]), float(value)]
        slc = grid.slice(normal=[0, 0, 1], origin=origin_pt)
        plotter.add_mesh(slc, name="_z_depth_slice", **_slice_mesh_kwargs)

    plotter.add_slider_widget(
        _depth_slice_cb,
        rng=[float(grid.bounds[4]), float(grid.bounds[5])],
        value=z_init,
        title="Elevation (m)",
        pointa=(0.1, 0.05),
        pointb=(0.9, 0.05),
        fmt="%.0f",
    )
    _depth_slice_cb(z_init)
else:
    for s in z_slices:
        origin_val = s["origin"] if s["origin"] is not None else float(mesh_center[2])
        origin_pt  = [float(mesh_center[0]), float(mesh_center[1]), float(origin_val)]
        slc = grid.slice(normal=[0, 0, 1], origin=origin_pt)
        plotter.add_mesh(slc, **_slice_mesh_kwargs)

# Mesh bounding box outline for spatial reference
plotter.add_mesh(grid.outline(), color="black", line_width=1)

# Receiver locations
if RECEIVER_FILE is not None:
    print(f"Loading receivers")
    rx = rx_locs
    if rx.ndim == 1:
        rx = rx.reshape(1, -1)
    if rx.shape[1] == 2:
        # 2-column array — append a constant Z column
        rx = np.hstack([rx, np.full((len(rx), 1), RECEIVER_Z_DEFAULT)])
    rx_pts = pv.PolyData(rx[:, :3].astype(float))
    actor = plotter.add_mesh(
        rx_pts,
        color=RECEIVER_COLOR,
        point_size=RECEIVER_POINT_SIZE,
        render_points_as_spheres=True,
        label=RECEIVER_LABEL,
    )
    if RECEIVER_LABEL is not None:
        plotter.add_legend(bcolor=(0.1, 0.1, 0.1), border=True)
    print(f"[INFO] {len(rx)} receiver locations rendered.")

    if SHOW_CLIP_POLYGON and clip_polygon_rings is not None:
        for _ring_xy in clip_polygon_rings:
            _ring_z = np.full((len(_ring_xy), 1), RECEIVER_Z_DEFAULT)
            _ring_pts = np.hstack([_ring_xy, _ring_z])
            poly_line = pv.lines_from_points(_ring_pts, close=True)
            plotter.add_mesh(poly_line, color=CLIP_POLYGON_COLOR, line_width=3)

plotter.add_axes(line_width=3)
plotter.show_grid()
# plotter.show(title="SimPEG Model Viewer")




# ============================================================
# STATIC SCREENSHOT (no sliders, with colour bar)
# ============================================================

# ---- Screenshot settings -----------------------------------
SHOT_FILE        = f"out/{inversion_dir}model_view.png"
SHOT_WINDOW_SIZE = (1920, 1080)        # pixels (width, height)

# Viewing direction in spherical coordinates (degrees).
# The camera sits on a sphere around the model centre and looks at it:
#   SHOT_THETA : polar angle from +z (0 = straight down from above,
#                90 = horizontal, side-on view)
#   SHOT_PHI   : azimuth from +x (East), counter-clockwise toward +y (North)
#                (0 = camera to the East, 90 = North, 180 = West, 270 = South)
SHOT_THETA       = 60.0
SHOT_PHI         = 225.0               # camera to the SW, looking NE
SHOT_ZOOM        = 1.25                 # >1 zooms in, <1 zooms out
SHOT_PARALLEL    = False               # True = orthographic projection
SHOT_SHIFT_UP = 0.10   # fraction of image height to move the model up (negative = down)

# 3-D volume cutoff (log10 resistivity); cells <= cutoff are shown.
# Set to None to hide the 3-D volume.
SHOT_CUTOFF      = np.log10(100)

# Horizontal z-plane elevation (m). Set to None for no z-plane.
SHOT_Z_PLANE     = None

SHOT_SHOW_RECEIVERS   = True
SHOT_SHOW_CLIP_POLY   = False
SHOT_SHOW_OUTLINE     = False
SHOT_TRANSPARENT_BG   = True

SHOT_TITLE_FONT_SIZE = 28
SHOT_LABEL_FONT_SIZE = 22

shot_sargs = dict(sargs,
                  title_font_size=SHOT_TITLE_FONT_SIZE,
                  label_font_size=SHOT_LABEL_FONT_SIZE)
# ------------------------------------------------------------

shot = pv.Plotter(off_screen=True, window_size=list(SHOT_WINDOW_SIZE))
_bar_added = False

# 3-D volume
if SHOT_CUTOFF is not None:
    _vol = grid.threshold(value=float(SHOT_CUTOFF), scalars=SCALAR_LABEL, method="lower")
    if _vol.n_cells > 0:
        shot.add_mesh(
            _vol,
            scalars=SCALAR_LABEL,
            cmap=COLORMAP,
            clim=scalar_range,
            opacity=MODEL_3D_OPACITY,
            show_edges=SHOW_MESH_EDGES,
            edge_color=EDGE_COLOR,
            edge_opacity=EDGE_OPACITY,
            line_width=EDGE_LINE_WIDTH,
            scalar_bar_args=shot_sargs,
            show_scalar_bar=not _bar_added,
        )
        _bar_added = True
    else:
        print(f"[WARN] No cells <= cutoff {SHOT_CUTOFF:.2f}; volume skipped.")

# Horizontal z-plane
if SHOT_Z_PLANE is not None:
    _zb = grid.bounds
    if not (_zb[4] <= SHOT_Z_PLANE <= _zb[5]):
        print(f"[WARN] z-plane {SHOT_Z_PLANE} m outside grid z-range "
              f"[{_zb[4]:.0f}, {_zb[5]:.0f}]; skipped.")
    else:
        _slc = grid.slice(
            normal=[0, 0, 1],
            origin=[float(mesh_center[0]), float(mesh_center[1]), float(SHOT_Z_PLANE)],
        )
        if _slc.n_cells > 0:
            shot.add_mesh(
                _slc,
                scalars=SCALAR_LABEL,
                cmap=COLORMAP,
                clim=scalar_range,
                show_edges=SHOW_MESH_EDGES,
                edge_color=EDGE_COLOR,
                edge_opacity=EDGE_OPACITY,
                line_width=EDGE_LINE_WIDTH,
                scalar_bar_args=shot_sargs,
                show_scalar_bar=not _bar_added,
            )
            _bar_added = True

# If neither volume nor plane was drawn, still show a colour bar
if not _bar_added:
    shot.add_scalar_bar(**sargs)  # needs a mapper; add an invisible dummy
    # (fallback: draw a hidden point with the colormap so the bar exists)
    _dummy = pv.PolyData(np.array([grid.center]))
    _dummy[SCALAR_LABEL] = [scalar_range[0]]
    shot.add_mesh(_dummy, scalars=SCALAR_LABEL, cmap=COLORMAP, clim=scalar_range,
                  opacity=0.0, scalar_bar_args=shot_sargs)

if SHOT_SHOW_OUTLINE:
    shot.add_mesh(grid.outline(), color="black", line_width=1)

if SHOT_SHOW_RECEIVERS and RECEIVER_FILE is not None:
    shot.add_mesh(
        pv.PolyData(rx[:, :3].astype(float)),
        color=RECEIVER_COLOR,
        point_size=RECEIVER_POINT_SIZE,
        render_points_as_spheres=True,
    )

if SHOT_SHOW_CLIP_POLY and clip_polygon_rings is not None:
    for _ring_xy in clip_polygon_rings:
        _ring_pts = np.hstack([_ring_xy, np.full((len(_ring_xy), 1), RECEIVER_Z_DEFAULT)])
        shot.add_mesh(pv.lines_from_points(_ring_pts, close=True),
                      color=CLIP_POLYGON_COLOR, line_width=3)

shot.add_axes(line_width=3)
shot.show_grid()

# ---- Camera from spherical angles --------------------------
_th = np.deg2rad(SHOT_THETA)
_ph = np.deg2rad(SHOT_PHI)
_dir = np.array([np.sin(_th) * np.cos(_ph),
                 np.sin(_th) * np.sin(_ph),
                 np.cos(_th)])
_focal = np.array(grid.center)
_dist = 2.0 * grid.length
# view-up = +z, except when looking straight down/up (then use the azimuth direction)
_up = (0, 0, 1) if np.sin(_th) > 1e-3 else (-np.cos(_ph), -np.sin(_ph), 0)

shot.camera.focal_point = _focal
shot.camera.position = _focal + _dist * _dir
shot.camera.up = _up
if SHOT_PARALLEL:
    shot.enable_parallel_projection()
shot.reset_camera()            # refit to the scene, keeping the view direction
shot.camera.zoom(SHOT_ZOOM)

# ---- Shift the model up in the frame -----------------------
if SHOT_SHIFT_UP:
    cam = shot.camera
    _pos = np.array(cam.position)
    _foc = np.array(cam.focal_point)
    _view = (_foc - _pos) / np.linalg.norm(_foc - _pos)
    _upv = np.array(cam.up, dtype=float)
    _upv -= _upv.dot(_view) * _view          # screen-up direction
    _upv /= np.linalg.norm(_upv)
    if cam.parallel_projection:
        _h = 2.0 * cam.parallel_scale        # visible height in world units
    else:
        _h = 2.0 * np.linalg.norm(_foc - _pos) * np.tan(np.deg2rad(cam.view_angle) / 2)
    _off = -SHOT_SHIFT_UP * _h * _upv        # move the camera down, so the model moves up
    cam.position = _pos + _off
    cam.focal_point = _foc + _off

shot.show(auto_close=False)
shot.screenshot(SHOT_FILE, transparent_background=SHOT_TRANSPARENT_BG)
shot.close()
print(f"[INFO] Screenshot saved to {SHOT_FILE}")
