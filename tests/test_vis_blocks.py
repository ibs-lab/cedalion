"""Tests for cedalion.vis.blocks."""

import numpy as np
import pyvista as pv
import trimesh

import cedalion
import cedalion.dataclasses as cdc
import cedalion.vis.blocks as vbx
from cedalion.geometry.photogrammetry.processors import geo3d_from_scan


def test_plot_surface_picked_landmarks_structure():
    """Picked landmarks carry the surface CRS and units, type and group "L".

    geo3d_from_scan concatenates them with sticker centers, which carry a
    ``group`` coordinate, so the result keeps one group label per point.
    """
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=100)
    surface = cdc.TrimeshSurface(mesh, crs="scan", units=cedalion.units.mm)
    plotter = pv.Plotter(off_screen=True)
    callbacks = []
    plotter.enable_surface_point_picking = lambda callback, **kwargs: callbacks.append(
        callback
    )
    get_landmarks = vbx.plot_surface(plotter, surface, pick_landmarks=True)
    picked = np.array([
        [100.0, 0.0, 0.0],
        [-100.0, 0.0, 0.0],
        [0.0, 0.0, 100.0],
        [0.0, 100.0, 0.0],
        [0.0, -100.0, 0.0],
    ])
    for point in picked:
        callbacks[0](point)
    plotter.close()

    landmarks = get_landmarks()

    assert landmarks.dims == ("label", "scan")
    assert landmarks.pint.units == cedalion.units.mm
    np.testing.assert_array_equal(landmarks.pint.dequantify().values, picked)
    assert list(landmarks.label.values) == ["Nz", "Iz", "Cz", "Lpa", "Rpa"]
    assert all(landmarks.type.values == cdc.PointType.LANDMARK)
    assert list(landmarks.group.values) == ["L"] * 5

    stickers = cdc.build_labeled_points(
        [[90.0, 10.0, 40.0]], crs="scan", units="mm", labels=["O-01"]
    ).assign_coords(group=("label", ["O"]))
    geo3d = geo3d_from_scan(stickers, landmarks)
    assert list(geo3d.group.values) == ["O"] + ["L"] * 5
