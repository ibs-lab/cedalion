import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

import cedalion
import cedalion.dataclasses as cdc
import cedalion.geometry.registration as reg

RADIUS = 90.0


def _sphere_scalp(subdivisions):
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=RADIUS)
    return cdc.TrimeshSurface(sphere, crs="ras", units=cedalion.units.mm)


def _labeled(points, labels, types, crs):
    return cdc.build_labeled_points(
        np.asarray(points, dtype=float), labels=labels, types=types, crs=crs, units="mm"
    )


def test_register_icp_returns_transforms_that_reduce_optode_error():
    """register_icp returns one 4x4 transform per loss and reduces the optode error.

    The probe is the sphere's landmarks and optodes, rotated by 10 degrees and
    shifted. The last transform maps the optodes closer to their true positions
    than the unregistered probe is.
    """
    rng = np.random.default_rng(0)
    scalp = _sphere_scalp(subdivisions=4)

    lm_labels = ["Nz", "Iz", "LPA", "RPA"]
    lm_pos = np.array(
        [[0, RADIUS, 0], [0, -RADIUS, 0], [-RADIUS, 0, 0], [RADIUS, 0, 0]]
    )
    directions = rng.normal(size=(20, 3))
    directions[:, 2] = np.abs(directions[:, 2])
    optodes = RADIUS * directions / np.linalg.norm(directions, axis=1, keepdims=True)

    R = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    t = np.array([3.0, -3.0, 5.0])
    probe = np.vstack([lm_pos, optodes]) @ R.T + t

    labels = lm_labels + [f"S{i}" for i in range(20)]
    types = [cdc.PointType.LANDMARK] * 4 + [cdc.PointType.SOURCE] * 20
    geo3d = _labeled(probe, labels, types, "pos")
    landmarks = _labeled(lm_pos, lm_labels, [cdc.PointType.LANDMARK] * 4, "ras")

    # register_icp samples the optodes with the global random state
    np.random.seed(0)
    losses, trafos = reg.register_icp(
        scalp, landmarks, geo3d, niterations=20, random_sample_fraction=0.5
    )

    assert len(trafos) == len(losses)
    assert all(trafo.shape == (4, 4) for trafo in trafos)

    M = trafos[-1]
    mapped = probe[4:] @ M[:3, :3].T + M[:3, 3]
    rms_before = np.sqrt(((probe[4:] - optodes) ** 2).sum(axis=1).mean())
    rms_after = np.sqrt(((mapped - optodes) ** 2).sum(axis=1).mean())
    assert rms_after < rms_before


def _grid_probe(probe_radius, stretch):
    """3x3 grid of sources and detectors around Cz and five landmarks on the sphere.

    The optodes lie on a sphere of radius probe_radius. With stretch, the nominal
    distances are the optode distances times stretch; otherwise they are None.
    """
    lm = {
        "Nz": [0, RADIUS, 0],
        "Iz": [0, -RADIUS, 0],
        "LPA": [-RADIUS, 0, 0],
        "RPA": [RADIUS, 0, 0],
        "Cz": [0, 0, RADIUS],
    }
    landmarks = _labeled(
        list(lm.values()), list(lm), [cdc.PointType.LANDMARK] * 5, "ras"
    )

    opt_labels, opt_pos, opt_types = [], [], []
    k = 0
    for i, th in enumerate(np.deg2rad([-20, 0, 20])):
        for j, ph in enumerate(np.deg2rad([-20, 0, 20])):
            p = np.array([np.sin(th), np.sin(ph), 0.0])
            p[2] = np.sqrt(1 - p[0] ** 2 - p[1] ** 2)
            if (i + j) % 2 == 0:
                opt_labels.append(f"S{k}")
                opt_types.append(cdc.PointType.SOURCE)
            else:
                opt_labels.append(f"D{k}")
                opt_types.append(cdc.PointType.DETECTOR)
            opt_pos.append(probe_radius * p)
            k += 1

    geo3d = _labeled(
        np.vstack([np.array(opt_pos), np.array(list(lm.values()), float)]),
        opt_labels + list(lm),
        opt_types + [cdc.PointType.LANDMARK] * 5,
        "pos",
    )
    positions = dict(zip(opt_labels, opt_pos))
    max_channel_length = 40 * probe_radius / RADIUS
    channels = [
        (s, d)
        for s in opt_labels
        if s.startswith("S")
        for d in opt_labels
        if d.startswith("D")
        and np.linalg.norm(positions[s] - positions[d]) < max_channel_length
    ]
    nominal = None
    if stretch is not None:
        nominal = {
            (s, d): stretch * float(np.linalg.norm(positions[s] - positions[d]))
            for s, d in channels
        }
    return geo3d, landmarks, channels, nominal


@pytest.mark.parametrize(
    ("probe_radius", "stretch"),
    [(RADIUS, 1.2), (RADIUS + 5.0, None)],
    ids=["stretched_nominal_distances", "optodes_above_scalp"],
)
def test_spring_icp_relaxes_springs_to_rest_length(probe_radius, stretch):
    """The relaxation continues until the springs are close to their rest lengths.

    All 12 springs of the grid can reach their rest lengths on the sphere, so the
    relaxed probe has zero spring errors. In the first case the rest lengths are
    20 % longer than the optode distances. In the second the optodes lie 5 mm above
    the scalp and nominal_distances is None, as in every caller: the projection onto
    the scalp shortens all channels below their rest lengths.
    """
    scalp = _sphere_scalp(subdivisions=5)
    geo3d, landmarks, channels, nominal = _grid_probe(probe_radius, stretch)

    _, result = reg.register_optodes_spring_icp(
        scalp,
        geo3d,
        channels,
        landmarks,
        nominal_distances=nominal,
        initial_align_mode="trans_rot",
    )

    assert result.converged
    assert np.abs(result.spring_errors.values).max() < 0.5


def test_spring_icp_converts_convergence_tol_to_scalp_units():
    """A tolerance in meters stops after as many iterations as the same one in mm."""
    scalp = _sphere_scalp(subdivisions=4)
    geo3d, landmarks, channels, _ = _grid_probe(RADIUS + 5.0, None)

    results = [
        reg.register_optodes_spring_icp(
            scalp,
            geo3d,
            channels,
            landmarks,
            convergence_tol=tol,
            initial_align_mode="trans_rot",
        )[1]
        for tol in [0.05 * cedalion.units.mm, 5e-5 * cedalion.units.m]
    ]

    assert results[0].converged
    assert results[0].n_iterations == results[1].n_iterations


@pytest.mark.parametrize(
    ("convergence_tol", "error"),
    [(0.01, TypeError), (0.01 * cedalion.units.Unit("1"), ValueError)],
    ids=["float", "dimensionless_for_mm_scalp"],
)
def test_spring_icp_rejects_invalid_convergence_tol(convergence_tol, error):
    scalp = _sphere_scalp(subdivisions=2)
    geo3d, landmarks, channels, _ = _grid_probe(RADIUS, None)

    with pytest.raises(error):
        reg.register_optodes_spring_icp(
            scalp, geo3d, channels, landmarks, convergence_tol=convergence_tol
        )


def test_align_and_relax_to_scalp_converts_convergence_tol_to_voxels(monkeypatch):
    """For a scalp in voxel space the tolerance is divided by the largest voxel edge."""
    import xarray as xr

    import cedalion.dot.head_model as hm

    captured = {}

    def fake_register(*args, convergence_tol, **kwargs):
        captured["convergence_tol"] = convergence_tol

    monkeypatch.setattr(hm, "register_optodes_spring_icp", fake_register)

    sphere = trimesh.creation.icosphere(subdivisions=1, radius=45.0)
    scalp = cdc.TrimeshSurface(sphere, crs="ijk", units=cedalion.units.Unit("1"))
    t_ijk2ras = xr.DataArray(
        np.diag([2.0, 2.0, 3.0, 1.0]), dims=["ras", "ijk"]
    ).pint.quantify("mm")
    head = hm.TwoSurfaceHeadModel(
        None, None, scalp, None, t_ijk2ras, None, None, None
    )

    head.align_and_relax_to_scalp(None, [], convergence_tol=0.03 * cedalion.units.mm)

    tol = captured["convergence_tol"]
    assert tol.dimensionless
    assert tol.magnitude == pytest.approx(0.01)
