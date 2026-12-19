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


def _icp_probe():
    """Sphere landmarks and 20 scalp vertices, rotated by 10 degrees and shifted.

    The optodes are vertices of the scalp mesh, so the closest vertices of the
    correctly mapped probe are the optodes themselves and the known transform fits
    the probe exactly.
    """
    rng = np.random.default_rng(0)
    scalp = _sphere_scalp(subdivisions=4)

    lm_labels = ["Nz", "Iz", "LPA", "RPA"]
    lm_pos = np.array(
        [[0, RADIUS, 0], [0, -RADIUS, 0], [-RADIUS, 0, 0], [RADIUS, 0, 0]]
    )
    vertices = scalp.mesh.vertices
    optodes = vertices[rng.choice(np.flatnonzero(vertices[:, 2] > 0), 20, False)]

    R = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    t = np.array([3.0, -3.0, 5.0])
    probe = np.vstack([lm_pos, optodes]) @ R.T + t

    labels = lm_labels + [f"S{i}" for i in range(20)]
    types = [cdc.PointType.LANDMARK] * 4 + [cdc.PointType.SOURCE] * 20
    geo3d = _labeled(probe, labels, types, "pos")
    landmarks = _labeled(lm_pos, lm_labels, [cdc.PointType.LANDMARK] * 4, "ras")
    return scalp, landmarks, geo3d, probe[4:], optodes


def test_register_icp_recovers_known_transform():
    """register_icp maps the moved probe back onto the true optode positions.

    The probe was moved by a known rotation and shift, so the last transform must
    map every optode back to its true position. The bound of 0.01 mm is far below
    the 6 mm spacing of the mesh vertices, so a fit with even one optode paired
    with a wrong vertex fails.
    """
    scalp, landmarks, geo3d, probe_optodes, optodes = _icp_probe()

    losses, trafos = reg.register_icp(
        scalp, landmarks, geo3d, niterations=20, random_sample_fraction=0.5, seed=0
    )

    assert len(trafos) == len(losses)
    assert all(trafo.shape == (4, 4) for trafo in trafos)

    M = trafos[-1]
    mapped = probe_optodes @ M[:3, :3].T + M[:3, 3]
    assert np.linalg.norm(mapped - optodes, axis=1).max() < 0.01


def test_register_icp_is_reproducible_with_seed():
    """The same seed gives the same transforms, whatever the global random state."""
    scalp, landmarks, geo3d, _, _ = _icp_probe()

    results = []
    for global_seed in [1, 2]:
        np.random.seed(global_seed)
        _, trafos = reg.register_icp(
            scalp, landmarks, geo3d, niterations=5, random_sample_fraction=0.5, seed=0
        )
        results.append(np.stack(trafos))

    np.testing.assert_array_equal(results[0], results[1])


def _grid_probe(probe_radius, stretch, max_channel_length=40.0):
    """3x3 grid of sources and detectors around Cz and five landmarks on the sphere.

    The optodes lie on a sphere of radius probe_radius. With stretch, the nominal
    distances are the optode distances times stretch; otherwise they are None.
    Channels join the sources and detectors closer than max_channel_length on the
    scalp: 40 mm gives the 12 neighbor springs, 75 mm adds the 8 springs from each
    corner to the far edges, which make the grid rigid.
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
    max_channel_length = max_channel_length * probe_radius / RADIUS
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


def test_spring_icp_stopping_point_does_not_depend_on_step_size():
    """Relaxations with step sizes 0.1 and 0.02 stop at the same positions.

    The relaxation stops when the residual tangential force falls below the
    tolerance, and the force at given positions does not depend on the step size.
    The rigid grid has one equilibrium on the sphere, so both runs stop within the
    same small distance of it: about 0.12 mm from the root of the tangential force
    on the exact sphere and 0.006 mm from each other. The bound of 0.05 mm is ten
    times smaller than the gap between the two stops when the step length decides.
    """
    scalp = _sphere_scalp(subdivisions=4)
    geo3d, landmarks, channels, nominal = _grid_probe(
        RADIUS, 1.2, max_channel_length=75.0
    )

    positions = []
    for step_size in [0.1, 0.02]:
        pos, result = reg.register_optodes_spring_icp(
            scalp,
            geo3d,
            channels,
            landmarks,
            nominal_distances=nominal,
            n_iter=1000,
            step_size=step_size,
            initial_align_mode="trans_rot",
        )
        assert result.converged
        positions.append(pos.pint.dequantify().values)

    assert np.linalg.norm(positions[0] - positions[1], axis=1).max() < 0.05


def test_spring_icp_reports_tangential_force_per_iteration():
    """The force record has one value per iteration and ends below the tolerance.

    Every earlier value is at or above the tolerance, because the relaxation stops at
    the first iteration whose force falls below it.
    """
    scalp = _sphere_scalp(subdivisions=5)
    geo3d, landmarks, channels, nominal = _grid_probe(RADIUS, 1.2)
    tol = 0.1

    _, result = reg.register_optodes_spring_icp(
        scalp,
        geo3d,
        channels,
        landmarks,
        nominal_distances=nominal,
        convergence_tol=tol * cedalion.units.mm,
        initial_align_mode="trans_rot",
    )

    force = result.max_tangential_force_per_iter
    assert result.converged
    assert force.shape == (result.n_iterations,)
    assert force[-1] < tol
    assert np.all(force[:-1] >= tol)
