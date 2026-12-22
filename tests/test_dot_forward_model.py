import json
import os
import shutil
import tempfile

import numpy as np
import pytest
import warnings as _warnings
from scipy.sparse import find
import sys
import xarray as xr

import cedalion.data
import cedalion.dot as cdot
import cedalion.dot.forward_model as fw
import cedalion.dataclasses as cdc
import cedalion.nirs
import cedalion.xrutils


try:
    src_path = os.path.abspath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "../plugins/nirfaster-uFF",
        )
    )
    if src_path not in sys.path:
        sys.path.append(src_path)

    import nirfasteruff

    NIRFASTERUFF_NOT_AVAILABLE = False
except ImportError:
    NIRFASTERUFF_NOT_AVAILABLE = True


skip_if_nirfaster_unavailable = pytest.mark.skipif(
    NIRFASTERUFF_NOT_AVAILABLE, reason="nirfaster-uff not available"
)


def allclose(A, B, atol=1e-8):
    """Check if two sparse matrices are equal within a tolerance."""
    # If you want to check matrix shapes as well
    if np.array_equal(A.shape, B.shape) == 0:
        return False
    r1, c1, v1 = find(A)
    r2, c2, v2 = find(B)
    index_match = np.array_equal(r1, r2) & np.array_equal(c1, c2)
    if index_match == 0:
        return False
    return np.allclose(v1, v2, atol=atol)


def test_TwoSurfaceHeadModel():
    # cedalion.xrutils.unit_stripping_is_error() # FIXME triggers only on GH Actions.
    ### tests only save and load methods so far
    # prepare test head
    (
        SEG_DATADIR,
        mask_files,
        landmarks_file,
    ) = cedalion.data.get_colin27_segmentation(downsampled=True)
    head = fw.TwoSurfaceHeadModel.from_segmentation(
        segmentation_dir=SEG_DATADIR,
        mask_files=mask_files,
        landmarks_ras_file=landmarks_file,
        # disable mesh smoothing and decimation to speed up runtime
        smoothing=0,
        brain_face_count=None,
        scalp_face_count=None,
    )
    # save to folder

    def iu(x):
        """Ignore units."""
        return x.pint.dequantify().values

    with tempfile.TemporaryDirectory() as dirpath:
        tmp_folder = os.path.join(dirpath, "test_head")
        head.save(tmp_folder)
        # load from folder
        head2 = fw.TwoSurfaceHeadModel.load(tmp_folder)
        # compare
        assert (head.landmarks == head2.landmarks).all()
        assert (head.segmentation_masks == head2.segmentation_masks).all()
        assert (head.brain.mesh.vertices == head2.brain.mesh.vertices).all()
        assert (head.brain.mesh.faces == head2.brain.mesh.faces).all()
        assert (iu(head.t_ijk2ras) == iu(head2.t_ijk2ras)).all()
        assert (iu(head.t_ras2ijk) == iu(head2.t_ras2ijk)).all()
        assert head2.landmarks.pint.units == head.landmarks.pint.units
        assert allclose(head.voxel_to_vertex_brain, head2.voxel_to_vertex_brain)
        assert allclose(head.voxel_to_vertex_scalp, head2.voxel_to_vertex_scalp)
        head2.apply_transform(head2.t_ijk2ras)  # used to raise NotImplementedError


def test_TwoSurfaceHeadModel_scaled_roundtrip():
    """save/load must round-trip a head whose CRS is no longer 'ijk'."""
    (
        SEG_DATADIR,
        mask_files,
        landmarks_file,
    ) = cedalion.data.get_colin27_segmentation(downsampled=True)
    head = fw.TwoSurfaceHeadModel.from_segmentation(
        segmentation_dir=SEG_DATADIR,
        mask_files=mask_files,
        landmarks_ras_file=landmarks_file,
        smoothing=0,
        brain_face_count=None,
        scalp_face_count=None,
    )
    landmarks_ras = head.landmarks.points.apply_transform(head.t_ijk2ras)
    # Rename the CRS dim so register_general_affine doesn't see duplicates.
    target_lm = (landmarks_ras * 1.05).rename(
        {landmarks_ras.points.crs: "subj_ras"}
    )
    scaled = head.scale_to_landmarks(target_lm)
    assert scaled.crs != "ijk"  # sanity: we actually left ijk

    def iu(x):
        return x.pint.dequantify().values

    with tempfile.TemporaryDirectory() as dirpath:
        tmp = os.path.join(dirpath, "scaled_head")
        scaled.save(tmp)
        reloaded = fw.TwoSurfaceHeadModel.load(tmp)
        # Used to raise AssertionError via the crs property.
        assert reloaded.crs == scaled.crs
        assert reloaded.brain.crs == scaled.brain.crs
        assert reloaded.brain.units == scaled.brain.units
        assert reloaded.scalp.crs == scaled.scalp.crs
        assert reloaded.scalp.units == scaled.scalp.units
        assert reloaded.t_ijk2ras.dims == scaled.t_ijk2ras.dims
        assert (iu(reloaded.t_ijk2ras) == iu(scaled.t_ijk2ras)).all()
        assert reloaded.landmarks.pint.units == scaled.landmarks.pint.units
        assert np.allclose(iu(reloaded.landmarks), iu(scaled.landmarks))
        repr(reloaded)


def test_TwoSurfaceHeadModel_from_manifest(tmp_path):
    """A manifest listing only masks and landmarks yields derived surfaces."""
    (
        SEG_DATADIR,
        mask_files,
        landmarks_file,
    ) = cedalion.data.get_colin27_segmentation(downsampled=True)

    # absolute paths override the manifest's folder as base directory
    manifest = {
        "format_version": 1,
        "name": "colin27_downsampled",
        "mask_files": {k: os.path.join(SEG_DATADIR, v) for k, v in mask_files.items()},
        "landmarks_ras_file": os.path.join(SEG_DATADIR, landmarks_file),
        "ras_crs": "subject",
    }
    fname = tmp_path / "headmodel_manifest.json"
    fname.write_text(json.dumps(manifest))

    head = fw.TwoSurfaceHeadModel.from_manifest(fname)

    assert head.crs == "ijk"
    assert head.t_ijk2ras.dims == ("subject", "ijk")
    assert head.t_ras2ijk.dims == ("ijk", "subject")
    assert head.landmarks is not None
    assert head.brain.nvertices > 0
    assert head.scalp.nvertices > 0

    manifest["format_version"] = 2
    fname.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="format_version"):
        fw.TwoSurfaceHeadModel.from_manifest(fname)


def test_TwoSurfaceHeadModel_from_manifest_relative_path(tmp_path, monkeypatch):
    """A relative manifest path yields the same landmarks as an absolute one."""
    (
        SEG_DATADIR,
        mask_files,
        landmarks_file,
    ) = cedalion.data.get_colin27_segmentation(downsampled=True)

    folder = tmp_path / "headmodel"
    folder.mkdir()
    for name in [*mask_files.values(), landmarks_file]:
        shutil.copyfile(os.path.join(SEG_DATADIR, name), folder / name)
    manifest = {
        "format_version": 1,
        "mask_files": mask_files,
        "landmarks_ras_file": landmarks_file,
    }
    (folder / "headmodel_manifest.json").write_text(json.dumps(manifest))

    head_abs = fw.TwoSurfaceHeadModel.from_manifest(
        folder / "headmodel_manifest.json"
    )
    monkeypatch.chdir(tmp_path)
    head_rel = fw.TwoSurfaceHeadModel.from_manifest("headmodel/headmodel_manifest.json")

    assert head_abs.landmarks.sizes["label"] > 0
    xr.testing.assert_identical(head_rel.landmarks, head_abs.landmarks)


@skip_if_nirfaster_unavailable
def test_run_nirfaster():
    """A minimal setup to run nirfaster."""

    volume = np.zeros((20, 20, 20), dtype=np.uint8)
    volume[1:-1, 1:-1, 1:-1] = 1

    src_pos = np.array([[1, 5, 10]])
    det_pos = np.array([[1, 15, 10]])

    solver = nirfasteruff.utils.get_solver()
    solver_opt = nirfasteruff.utils.SolverOptions()

    # meshing parameters; should be adjusted depending on the user's need
    meshingparam = nirfasteruff.utils.MeshingParams(
        facet_distance=1.0,
        facet_size=1.0,
        general_cell_size=2.0,
        lloyd_smooth=0,
    )

    # create a nirfaster mesh
    mesh = nirfasteruff.base.stndmesh()

    props = np.zeros((2, 4))
    # absorption, scattering, anisotropy, refraction
    props[0, :] = [0.0, 0.0, 1.0, 1.0]  # background
    props[1, :] = [0.02, 1.1, 0.001, 1.0]

    # make the optical property matrix; unit in mm-1
    tissueprop = np.zeros((1, 4))
    for i in range(tissueprop.shape[0]):
        tissueprop[i, 0] = i + 1
        tissueprop[i, 1] = props[i + 1, 0]
        tissueprop[i, 2] = props[i + 1, 1] * (1 - props[i + 1, 2])
        tissueprop[i, 3] = props[i + 1, 3]

    # all optodes x all optodes
    sources = nirfasteruff.base.optode(coord=src_pos)
    detectors = nirfasteruff.base.optode(coord=det_pos)
    n_optodes = src_pos.shape[0]
    link = np.zeros((n_optodes * n_optodes, 3), dtype=np.int32)
    ch = 0
    for i_s in range(len(src_pos)):
        for i_d in range(len(det_pos)):
            link[ch, 0] = i_s + 1
            link[ch, 1] = i_d + 1
            link[ch, 2] = 1
            ch += 1

    # construct the mesh
    mesh.from_volume(
        volume,
        param=meshingparam,
        prop=tissueprop,
        src=sources,
        det=detectors,
        link=link,
    )
    # calculate the interpolation functions to and from voxel space
    igrid = np.arange(volume.shape[0])
    jgrid = np.arange(volume.shape[1])
    kgrid = np.arange(volume.shape[2])
    mesh.gen_intmat(igrid, jgrid, kgrid)
    # calculate fluence
    data, _ = mesh.femdata(0, solver=solver, opt=solver_opt)



@pytest.mark.parametrize("drop_index", [False, True])
def test_stacking_flat_channel(drop_index):
    # deliberately not sorted: unstacking must restore this order and not a
    # lexicographically sorted one.
    channel = ["S2D1", "S1D10", "S1D2", "S1D1"]
    source = ["S2", "S1", "S1", "S1"]
    detector = ["D1", "D10", "D2", "D1"]
    time = [1.,2.,3.,4.,5.]
    wavelength = [850., 760.]

    nch = len(channel)
    nt = len(time)
    nwl = len(wavelength)

    ts = cdc.build_timeseries(
        np.arange(nch * nwl * nt).reshape(nch, nwl, nt),
        dims=["channel", "wavelength", "time"],
        channel=channel,
        time=time,
        value_units="mV",
        time_units="s",
        other_coords={
            "wavelength": wavelength,
            "source": ("channel", source),
            "detector": ("channel", detector),
        },
    )

    # flat_channel : ('wavelength', 'channel')
    stacked = fw.stack_flat_channel(ts)

    if drop_index:
        # DataArray.stack creates a MultiIndex. Operations like xr.dot or the
        # construction in compute_stacked_sensitivity yield a flat_channel dim
        # with plain coordinates only. Test unstacking for this case, too.
        stacked = stacked.reset_index("flat_channel")
        assert "flat_channel" not in stacked.indexes

    unstacked = fw.unstack_flat_channel(stacked)

    assert stacked.dims == ("time", "flat_channel")  # stacked dim at the end

    assert all(stacked.time == time)
    assert all(unstacked.time == time)

    assert all(stacked.channel == np.hstack((channel, channel)))
    assert all(stacked.source == np.hstack((source, source)))
    assert all(stacked.detector == np.hstack((detector, detector)))

    assert all(stacked.wavelength == [wavelength[0]] * nch + [wavelength[1]] * nch)

    assert unstacked.dims == ("time", "wavelength", "channel")  # stacked dim replaced

    # coordinate order must be preserved
    assert list(unstacked.channel.values) == channel
    assert list(unstacked.source.values) == source
    assert list(unstacked.detector.values) == detector
    assert list(unstacked.wavelength.values) == wavelength

    assert (ts.values == unstacked.transpose(*ts.dims).values).all()

    assert unstacked.source.dims == ("channel",)
    assert unstacked.detector.dims == ("channel",)

    assert ts.pint.units == stacked.pint.units == unstacked.pint.units


@pytest.mark.parametrize("drop_index", [False, True])
def test_stacking_flat_vertex(drop_index):
    # deliberately not sorted: unstacking must restore this order and not a
    # sorted one.
    vertex = [3, 1, 2]
    parcel = ["b", "a", "b"]
    time = [1.,2.,3.,4.,5.]
    chromo = ["HbR", "HbO"]

    nvx = len(vertex)
    nt = len(time)
    nchr = len(chromo)

    ts = xr.DataArray(
        np.arange(nvx * nchr * nt).reshape(nvx, nchr, nt),
        dims = ["vertex", "chromo", "time"],
        coords={
            "time" : time,
            "vertex" : vertex,
            "parcel" : ("vertex", parcel),
            "chromo" : chromo
        },
        attrs= {"units" : "uM"}
    ).pint.quantify()

    ts.time.attrs["units"] = "s"

    # flat_vertex : ('chromo', 'vertex')
    stacked = fw.stack_flat_vertex(ts)

    if drop_index:
        # DataArray.stack creates a MultiIndex. Operations like xr.dot or the
        # construction in compute_stacked_sensitivity yield a flat_vertex dim
        # with plain coordinates only. Test unstacking for this case, too.
        stacked = stacked.reset_index("flat_vertex")
        assert "flat_vertex" not in stacked.indexes

    unstacked = fw.unstack_flat_vertex(stacked)

    assert stacked.dims == ("time", "flat_vertex")  # stacked dim at the end

    assert all(stacked.time == time)
    assert all(unstacked.time == time)

    assert all(stacked.vertex == np.hstack((vertex, vertex)))
    assert all(stacked.parcel == np.hstack((parcel, parcel)))

    assert all(stacked.chromo == [chromo[0]] * nvx + [chromo[1]] * nvx)

    assert unstacked.dims == ("time", "chromo", "vertex")  # stacked dim replaced

    # coordinate order must be preserved
    assert list(unstacked.vertex.values) == vertex
    assert list(unstacked.parcel.values) == parcel
    assert list(unstacked.chromo.values) == chromo

    assert (ts.values == unstacked.transpose(*ts.dims).values).all()

    assert unstacked.parcel.dims == ("vertex",)

    assert ts.pint.units == stacked.pint.units == unstacked.pint.units


@pytest.mark.parametrize("n_wavelength", [1, 2,3])
@pytest.mark.parametrize("n_chromo", [1, 2, 3])
@pytest.mark.parametrize("vertex_dim", ["vertex", "kernel"])
def test_compute_stacked_sensitivity(monkeypatch, n_wavelength, n_chromo, vertex_dim):
    channels = ["S1D1", "S1D2"]
    source = ["S1", "S1"]
    detector = ["D1", "D2"]
    vertices = [0,1,2]
    is_brain = [True, True, False]

    wavelengths = [800, 810, 820][:n_wavelength]
    chromos = ["C0", "C1", "C2"][:n_chromo]

    # monkey patch get_extinction_coefficients to yield dummy values for n_chromo
    def mock_get_ext(spectrum, wavelengths):
        ec = np.arange(n_wavelength * n_chromo).reshape(n_chromo, n_wavelength)
        ec = xr.DataArray(
            ec,
            dims=["chromo", "wavelength"],
            coords={
                "chromo": chromos,
                "wavelength": wavelengths,
            },
        ).pint.quantify("1 / millimeter / molar")
        return ec

    monkeypatch.setattr(cedalion.nirs, "get_extinction_coefficients", mock_get_ext)

    # generate dummy sensitivity values
    Adot = np.arange(len(channels) * len(vertices) * n_wavelength)
    Adot = Adot.reshape(len(channels), len(vertices), n_wavelength)

    Adot = xr.DataArray(
        Adot,
        dims=["channel", vertex_dim, "wavelength"],
        coords={
            "channel": ("channel", channels),
            "source": ("channel", source),
            "detector": ("channel", detector),
            "wavelength": ("wavelength", wavelengths),
            "is_brain": (vertex_dim, is_brain),
        },
        attrs={"units": "mm"},
    )

    stacked = fw.ForwardModel.compute_stacked_sensitivity(Adot)

    if vertex_dim == "vertex":
        assert stacked.dims == ("flat_channel", "flat_vertex")
    elif vertex_dim == "kernel":
        assert stacked.dims == ("flat_channel", "flat_kernel")
    else:
        raise ValueError("unreachable")

    if n_wavelength == 1:
        flat_channel = ["S1D1", "S1D2"]
        flat_wavelength = [800, 800]
        flat_source = ["S1", "S1"]
        flat_detector = ["D1", "D2"]
    elif n_wavelength == 2:
        flat_channel = ["S1D1", "S1D2", "S1D1", "S1D2"]
        flat_wavelength = [800, 800, 810, 810]
        flat_source = ["S1", "S1", "S1", "S1"]
        flat_detector = ["D1", "D2", "D1", "D2"]
    elif n_wavelength == 3:
        flat_channel = ["S1D1", "S1D2", "S1D1", "S1D2", "S1D1", "S1D2"]
        flat_wavelength = [800, 800, 810, 810, 820, 820]
        flat_source = ["S1", "S1", "S1", "S1", "S1", "S1"]
        flat_detector = ["D1", "D2", "D1", "D2", "D1", "D2"]

    if n_chromo == 1:
        flat_vertex_coords = [0, 1, 2]
        flat_is_brain = [True, True, False]
        flat_chromo = ["C0", "C0", "C0"]
    elif n_chromo == 2:
        flat_vertex_coords = [0, 1, 2, 0, 1, 2]
        flat_is_brain = [True, True, False, True, True, False]
        flat_chromo = ["C0", "C0", "C0", "C1", "C1", "C1"]
    elif n_chromo == 3:
        flat_vertex_coords = [0, 1, 2, 0, 1, 2, 0, 1, 2]
        flat_is_brain = [True, True, False, True, True, False, True, True, False]
        flat_chromo = ["C0", "C0", "C0", "C1", "C1", "C1", "C2", "C2", "C2"]

    vertex_coords = getattr(stacked, vertex_dim)

    assert all(vertex_coords == np.asarray(flat_vertex_coords))
    assert all(stacked.is_brain == np.asarray(flat_is_brain))
    assert all(stacked.chromo == np.asarray(flat_chromo))
    assert all(stacked.channel == np.asarray(flat_channel))
    assert all(stacked.wavelength == np.asarray(flat_wavelength))
    assert all(stacked.source == np.asarray(flat_source))
    assert all(stacked.detector == np.asarray(flat_detector))

    assert stacked.attrs["units"] == "1 / molar"


def test_image_to_channel_space():
    Adot = xr.DataArray(
        np.ones((4, 3, 2), dtype=np.float32),
        dims=["channel", "vertex", "wavelength"],
        coords={
            "channel":   ("channel", ["S1D1", "S2D1", "S10D1", "S3D2"]),
            "source":    ("channel", ["S1", "S2", "S10", "S3"]),
            "detector":  ("channel", ["D1", "D1", "D1", "D2"]),
            "wavelength":("wavelength", [760., 850.]),
            "is_brain":  ("vertex", [True, True, False]),
        },
        attrs={"units": "mm"},
    )

    img_mua = xr.DataArray(
        np.ones((3,5,2)),
        dims=("vertex","time", "wavelength"),
        attrs={"units": "1/mm"},
    )


    img_conc = xr.DataArray(
        np.ones((3,5,2)),
        dims=("vertex","time", "chromo"),
        attrs={"units": "uM"},
    )

    for img in [img_mua, img_conc]:
        ts = fw.image_to_channel_space(Adot, img, "prahl")

        assert set(ts.dims) == {"channel", "wavelength", "time"}
        assert cedalion.xrutils.check_units(ts, "")
        assert list(ts.channel.values) == list(Adot.channel.values)


def test_scale_to_landmarks():
    """Round-trip self-consistency for TwoSurfaceHeadModel.scale_to_landmarks.

    Scale colin27 onto icbm152's landmarks, then verify the resulting
    colin27_scaled.landmarks land near icbm152.landmarks. They should agree
    within around 5% of head extent.
    """
    icbm = cdot.get_standard_headmodel("icbm152")
    colin = cdot.get_standard_headmodel("colin27")

    # Bring icbm152 landmarks into mm-RAS, then rename CRS dim to avoid
    # a collision with colin27's "mni" CRS inside register_general_affine.
    target_lm = icbm.landmarks.points.apply_transform(icbm.t_ijk2ras).pint.to("mm")
    target_lm = target_lm.rename({target_lm.points.crs: "subj_ras"})

    scaled_colin = colin.scale_to_landmarks(target_lm)

    # After scale_to_landmarks the head model's landmarks already live in the
    # target frame ("subj_ras"); just convert units for comparison.
    scaled_lm = scaled_colin.landmarks.pint.to("mm")

    common = sorted(set(scaled_lm.label.values) & set(target_lm.label.values))
    assert len(common) >= 4, f"need >=4 common labels, got {len(common)}: {common}"

    scaled = scaled_lm.sel(label=common).pint.dequantify().values
    target = target_lm.sel(label=common).pint.dequantify().values

    diag = float(np.linalg.norm(target.max(0) - target.min(0)))
    assert 100.0 < diag < 350.0, f"unexpected head diag: {diag} mm"

    resid = np.linalg.norm(scaled - target, axis=1)
    assert np.median(resid) < 0.05 * diag, (
        f"median residual {np.median(resid):.2f} mm > 5% of diag {diag:.1f} mm"
    )
    assert resid.max() < 0.10 * diag, (
        f"max residual {resid.max():.2f} mm > 10% of diag {diag:.1f} mm"
    )

    s_ext = scaled.max(0) - scaled.min(0)
    t_ext = target.max(0) - target.min(0)
    rel_err = np.abs(s_ext - t_ext) / t_ext
    assert (rel_err < 0.05).all(), (
        f"bbox extents differ by {rel_err} (>5%): scaled={s_ext}, target={t_ext}"
    )


def _icbm152_target_landmarks_subj_ras(labels):
    """Helper: pull a subset of icbm152 landmarks into a "subj_ras" mm frame."""
    icbm = cdot.get_standard_headmodel("icbm152")
    lm = icbm.landmarks.points.apply_transform(icbm.t_ijk2ras).pint.to("mm")
    lm = lm.sel(label=lm.label.isin(labels))
    return lm.rename({lm.points.crs: "subj_ras"})


def test_scale_to_landmarks_warns_on_coplanar_fiducials():
    """4 nearly-coplanar fiducials trigger a coplanarity UserWarning."""
    target = _icbm152_target_landmarks_subj_ras(["Nz", "Iz", "LPA", "RPA"])
    colin = cdot.get_standard_headmodel("colin27")
    with pytest.warns(UserWarning, match="coplanar"):
        colin.scale_to_landmarks(target)


def test_scale_to_landmarks_no_warning_with_cz_added():
    """Adding Cz lifts the source out of the fiducial plane and silences warning."""
    target = _icbm152_target_landmarks_subj_ras(["Nz", "Iz", "LPA", "RPA", "Cz"])
    colin = cdot.get_standard_headmodel("colin27")
    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        colin.scale_to_landmarks(target)


def test_scale_to_landmarks_no_warning_full_1010():
    """Full 10-10 landmark set is well-distributed; no coplanarity warning."""
    icbm = cdot.get_standard_headmodel("icbm152")
    target = icbm.landmarks.points.apply_transform(icbm.t_ijk2ras).pint.to("mm")
    target = target.rename({target.points.crs: "subj_ras"})
    colin = cdot.get_standard_headmodel("colin27")
    with _warnings.catch_warnings():
        _warnings.simplefilter("error", UserWarning)
        colin.scale_to_landmarks(target)


def test_scale_to_landmarks_with_colliding_crs_name():
    """Regression for CRS-name collision in scale_to_landmarks.

    Target_landmarks with a CRS name that collides with the head model's
    t_ijk2ras dims (e.g. crs="ijk" against an atlas whose t_ijk2ras has dims
    ["mni","ijk"]) must succeed end-to-end.
    scale_to_landmarks now internally renames the colliding CRS to a unique
    placeholder so the result is unambiguous.
    """
    colin = cdot.get_standard_headmodel("colin27")

    # Reuse colin's own landmarks (so registration is well-conditioned) but
    # force the CRS dim name to "ijk" so it collides with colin.t_ijk2ras.dims.
    target = colin.landmarks.points.apply_transform(colin.t_ijk2ras).pint.to("mm")
    target = target.rename({target.points.crs: "ijk"})
    assert "ijk" in colin.t_ijk2ras.dims  # precondition for the collision

    scaled = colin.scale_to_landmarks(target)

    assert scaled.t_ijk2ras.ndim == 2
    assert scaled.t_ijk2ras.shape == (4, 4)
    assert scaled.t_ras2ijk.shape == (4, 4)
    assert len(set(scaled.t_ijk2ras.dims)) == 2  # no duplicate dim names


# --- adjoint sensitivity normalization -------------------------------------------
#
# For a uniform change of the absorption coefficient the sensitivities of a channel
# have to sum up to the mean photon pathlength <L> = -d ln(Phi_s(d)) / d mu_a. The
# finite difference reference is obtained from the same forward solver with a
# slightly increased absorption.


def _slab_head_and_probe(tmp_dir):
    """A two layer slab (scalp above brain) with a source-detector pair on top."""
    import nibabel as nib
    import pandas as pd

    nx, ny, nz = 50, 40, 30
    scalp = np.zeros((nx, ny, nz), np.uint8)
    gm = np.zeros((nx, ny, nz), np.uint8)
    scalp[:, :, 2:7] = 1
    gm[:, :, 7:] = 1
    for name, mask in [("scalp", scalp), ("gm", gm)]:
        nib.save(nib.Nifti1Image(mask, np.eye(4)), os.path.join(tmp_dir, f"{name}.nii"))

    head = fw.TwoSurfaceHeadModel.from_segmentation(
        tmp_dir,
        mask_files={"scalp": "scalp.nii", "gm": "gm.nii"},
        brain_seg_types=["gm"],
        scalp_seg_types=["scalp"],
        smoothing=0,
        brain_face_count=None,
        scalp_face_count=None,
    )

    geo3d = cdc.build_labeled_points(
        np.array([[15.0, 20.0, 2.0], [35.0, 20.0, 2.0]]),
        labels=["S1", "D1"],
        types=[cdc.PointType.SOURCE, cdc.PointType.DETECTOR],
        crs="ijk",
        units="1",
    )
    meas_list = pd.DataFrame(
        {
            "source": ["S1"],
            "detector": ["D1"],
            "channel": ["S1D1"],
            "wavelength": [760.0],
        }
    )
    return head, geo3d, meas_list


def _mcx_backend():
    """Return a pmcx-like module that can run on this machine or None."""
    probe = dict(
        nphoton=1000,
        vol=np.ones((10, 10, 10), np.uint8),
        tstart=0,
        tend=5e-9,
        tstep=5e-9,
        srcpos=[5, 5, 0.5],
        srcdir=[0, 0, 1],
        prop=np.array([[0, 0, 1, 1], [0.02, 1.0, 0.01, 1.0]]),
        issrcfrom0=1,
        isnormalized=1,
        outputtype="fluence",
        issavedet=0,
        unitinmm=1.0,
    )
    for name, cuda in [("pmcx", True), ("pmcxcl", False)]:
        try:
            module = __import__(name)
            module.run(probe)
            return module, cuda
        except Exception:
            continue
    return None, None


def _mcx_mean_pathlength(module, fwm, delta_mua=0.002, nphoton=2e7, seed=4711):
    """-d ln(Phi_s(d)) / d mu_a by finite differences with correlated sampling.

    With a fixed RNG seed MCX traces identical photon paths for both absorption
    values (absorption is applied as analytic weighting), so the derivative of the
    fluence in the detector voxel is almost free of Monte Carlo noise.
    """
    src = fwm.optode_pos.values[0] + 0.5
    det = tuple(fwm.optode_pos.values[1].astype(int))
    fluences = []
    for dmua in [0.0, delta_mua]:
        prop = fwm.tissue_properties[:, :, 0].copy()
        prop[1:, 0] += dmua
        cfg = dict(
            nphoton=nphoton,
            vol=fwm.volume,
            tstart=0,
            tend=5e-9,
            tstep=5e-9,
            srcpos=src,
            srcdir=fwm.optode_dir.values[0],
            srctype="isotropic",
            prop=prop,
            issrcfrom0=1,
            isnormalized=1,
            outputtype="fluence",
            issavedet=0,
            unitinmm=fwm.unitinmm,
            seed=seed,
        )
        fluences.append(module.run(cfg)["flux"][:, :, :, 0][det])
    return (np.log(fluences[0]) - np.log(fluences[1])) / delta_mua


def test_mcx_sensitivity_sums_to_mean_pathlength():
    """sum_v Adot[v] must equal the mean photon pathlength of the channel.

    Regression test: with pencil beam sources the sum exceeded the finite difference
    reference by a geometry dependent factor of about 2.
    """
    module, cuda = _mcx_backend()
    if module is None:
        pytest.skip("neither pmcx nor pmcxcl can run on this machine")

    with tempfile.TemporaryDirectory() as tmp_dir:
        head, geo3d, meas_list = _slab_head_and_probe(tmp_dir)
        fwm = fw.ForwardModel(head, geo3d, meas_list)

        fluence_fname = os.path.join(tmp_dir, "fluence.h5")
        sens_fname = os.path.join(tmp_dir, "Adot.nc")
        fwm.compute_fluence_mcx(fluence_fname, nphoton=2e7, cuda=cuda, seed=1234)
        fwm.compute_sensitivity(fluence_fname, sens_fname)
        Adot = cedalion.io.forward_model.load_Adot(sens_fname)

        sum_adot = float(Adot.sel(channel="S1D1", wavelength=760.0).sum())
        mean_pathlength = _mcx_mean_pathlength(module, fwm)

    # the normalization uses the fluence in a single voxel, which carries Monte
    # Carlo noise of a few percent at 2e7 photons
    assert abs(sum_adot / mean_pathlength - 1) < 0.2


@skip_if_nirfaster_unavailable
def test_nirfaster_sensitivity_sums_to_mean_pathlength():
    """sum_v Adot[v] must equal the mean photon pathlength of the channel.

    Regression test: normalizing with the boundary amplitude instead of the fluence
    at the (moved) source position doubled the sensitivity.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        head, geo3d, meas_list = _slab_head_and_probe(tmp_dir)
        fwm = fw.ForwardModel(head, geo3d, meas_list)

        fluence_fname = os.path.join(tmp_dir, "fluence.h5")
        sens_fname = os.path.join(tmp_dir, "Adot.nc")
        fwm.compute_fluence_nirfaster(fluence_fname)
        fwm.compute_sensitivity(fluence_fname, sens_fname)
        Adot = cedalion.io.forward_model.load_Adot(sens_fname)
        sum_adot = float(Adot.sel(channel="S1D1", wavelength=760.0).sum())

        # finite difference reference: the fluence at the detector position for a
        # slightly increased absorption, computed with the same solver
        with cedalion.io.forward_model.FluenceFile(fluence_fname, "r") as f:
            phi_s_at_d = float(
                f.get_fluence_at_optodes().loc["S1", "D1", 760.0].values
            )

        delta_mua = 0.002
        fwm.tissue_properties[1:, 0, :] += delta_mua
        fluence_fname2 = os.path.join(tmp_dir, "fluence2.h5")
        fwm.compute_fluence_nirfaster(fluence_fname2)
        with cedalion.io.forward_model.FluenceFile(fluence_fname2, "r") as f:
            phi_s_at_d2 = float(
                f.get_fluence_at_optodes().loc["S1", "D1", 760.0].values
            )

    mean_pathlength = (np.log(phi_s_at_d) - np.log(phi_s_at_d2)) / delta_mua

    assert abs(sum_adot / mean_pathlength - 1) < 0.1
