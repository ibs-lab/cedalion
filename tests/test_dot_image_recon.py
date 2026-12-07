import cedalion.dot as dot
import cedalion.dot.forward_model as fwm
import cedalion.nirs as nirs
import cedalion.typing as cdt
import numpy as np
import xarray as xr
import cedalion.xrutils as xrutils
import pytest
from dataclasses import dataclass




@dataclass
class ReconData:
    Adot: xr.DataArray
    x_true : cdt.NDTimeSeries
    y : cdt.NDTimeSeries
    c_meas : cdt.NDTimeSeries

@pytest.fixture
def recon_data():
    rng = np.random.default_rng(seed=42)

    nchannel = 50
    nvertex = 20
    nwavelength = 2

    channel = [f"C{c:02d}" for c in range(1, nchannel + 1)]
    wavelength = [760.0, 850.0]

    Adot = xr.DataArray(
        rng.uniform(0.1, 20.0, size=(nchannel, nvertex, nwavelength)),
        dims=["channel", "vertex", "wavelength"],
        coords={
            "is_brain": ("vertex", [True] * 15 + [False] * 5),
            "channel": channel,
            "source": ("channel", [f"S{c:02d}" for c in range(1, nchannel + 1)]),
            "detector": ("channel", [f"D{c:02d}" for c in range(1, nchannel + 1)]),
            "wavelength": wavelength,
        },
    )

    x_true = xr.DataArray(
        np.zeros(Adot.sizes["vertex"]),
        dims=["vertex"],
        coords={"is_brain": ("vertex", Adot.is_brain.values)},
    )

    x_true[5:15] = 1.0

    y = xrutils.contract(Adot, x_true, "vertex")

    c_meas = xr.DataArray(
        np.ones((nchannel, nwavelength)),
        dims=["channel", "wavelength"],
        coords={
            "channel": channel,
            "wavelength": wavelength,
        },
    )

    return ReconData(Adot, x_true, y, c_meas)


# FIXME mock implementation for spatial basis functions
@pytest.mark.parametrize("lambda_R_conc", [None, 1.])
@pytest.mark.parametrize("apply_c_meas", [False, True])
@pytest.mark.parametrize("alpha_spatial", [None, 1.])
@pytest.mark.parametrize("brain_only", [False, True])
@pytest.mark.parametrize("recon_mode", ["mua", "conc", "mua2conc"])
def test_image_recon(
    recon_data: ReconData,
    recon_mode,
    brain_only,
    alpha_spatial,
    apply_c_meas,
    lambda_R_conc,
):

    xrutils.unit_stripping_is_error(True)

    print(
        f"{recon_mode=} {brain_only=} {alpha_spatial=} {apply_c_meas=} {lambda_R_conc=}"
    )

    recon = dot.ImageRecon(
        recon_data.Adot,
        recon_mode=recon_mode,
        brain_only=brain_only,
        spatial_basis_functions=None,
        alpha_meas=1e-6,
        alpha_spatial=alpha_spatial,
        apply_c_meas=apply_c_meas,
        lambda_R_conc= lambda_R_conc,
    )

    if apply_c_meas:
        c_meas = recon_data.c_meas
    else:
        c_meas = None

    x_reco = recon.reconstruct(recon_data.y, c_meas)

    if brain_only:
        nv_brain = np.sum(recon_data.x_true.is_brain.values)
        assert x_reco.shape == (2, nv_brain)
    else:
        assert x_reco.shape == (2, len(recon_data.x_true))


    assert not np.iscomplex(x_reco.data).any()


def _reconstruct_dequantified(recon: dot.ImageRecon, y, c_meas=None):
    img = recon.reconstruct(y, c_meas).pint.dequantify()
    return img.transpose("vertex", ...)


@pytest.mark.parametrize("alpha_spatial", [None, 1.0])
@pytest.mark.parametrize("recon_mode", ["mua", "conc", "mua2conc"])
def test_image_recon_channel_order_independence(
    recon_data: ReconData, recon_mode, alpha_spatial
):
    """Reconstructions must not depend on the order of channels and wavelengths in y.

    Regression test: in recon_mode 'conc' the stacked (wavelength, channel) axis of
    y was matched to the pseudo-inverse by position instead of by label.
    """
    rng = np.random.default_rng(seed=1)

    recon = dot.ImageRecon(
        recon_data.Adot,
        recon_mode=recon_mode,
        alpha_meas=1e-6,
        alpha_spatial=alpha_spatial,
    )

    y = recon_data.y
    img_ref = _reconstruct_dequantified(recon, y)

    y_shuffled = y.isel(channel=rng.permutation(y.sizes["channel"]))
    img_shuffled = _reconstruct_dequantified(recon, y_shuffled)
    xr.testing.assert_allclose(img_ref, img_shuffled)

    y_wl_reversed = y.isel(wavelength=[1, 0])
    img_wl_reversed = _reconstruct_dequantified(recon, y_wl_reversed)
    xr.testing.assert_allclose(img_ref, img_wl_reversed)


@pytest.mark.parametrize("apply_c_meas", [False, True])
@pytest.mark.parametrize("alpha_spatial", [None, 1.0])
@pytest.mark.parametrize("recon_mode", ["mua", "conc", "mua2conc"])
def test_image_recon_pruned_channels(
    recon_data: ReconData, recon_mode, alpha_spatial, apply_c_meas
):
    """Reconstructing from a channel subset must use a pseudo-inverse of that subset.

    Regression test: previously the columns of the full pseudo-inverse were selected,
    which is equivalent to treating pruned channels as zero-valued measurements.
    """
    rng = np.random.default_rng(seed=2)

    keep = sorted(rng.choice(recon_data.Adot.channel.values, size=30, replace=False))
    y_pruned = recon_data.y.sel(channel=keep)

    c_meas = xr.DataArray(
        rng.uniform(0.5, 2.0, size=recon_data.c_meas.shape),
        dims=recon_data.c_meas.dims,
        coords=recon_data.c_meas.coords,
    )
    c_meas_pruned = c_meas.sel(channel=keep) if apply_c_meas else None

    kwargs = dict(
        recon_mode=recon_mode,
        alpha_meas=1e-6,
        alpha_spatial=alpha_spatial,
        apply_c_meas=apply_c_meas,
    )

    recon_full = dot.ImageRecon(recon_data.Adot, **kwargs)
    recon_pruned = dot.ImageRecon(recon_data.Adot.sel(channel=keep), **kwargs)

    img_full_W = _reconstruct_dequantified(recon_full, y_pruned, c_meas_pruned)
    img_pruned_W = _reconstruct_dequantified(recon_pruned, y_pruned, c_meas_pruned)

    xr.testing.assert_allclose(img_full_W, img_pruned_W)

    # after a reconstruction with pruned channels, the full data set must still be
    # reconstructed with the full pseudo-inverse
    img_full = _reconstruct_dequantified(
        recon_full, recon_data.y, c_meas if apply_c_meas else None
    )
    recon_full2 = dot.ImageRecon(recon_data.Adot, **kwargs)
    img_full2 = _reconstruct_dequantified(
        recon_full2, recon_data.y, c_meas if apply_c_meas else None
    )
    xr.testing.assert_allclose(img_full, img_full2)


@pytest.mark.parametrize("recon_mode", ["mua", "conc"])
def test_image_recon_c_meas_order_independence(recon_data: ReconData, recon_mode):
    """c_meas is matched to the sensitivity matrix by channel and wavelength labels."""
    rng = np.random.default_rng(seed=3)

    c_meas = xr.DataArray(
        rng.uniform(0.5, 2.0, size=recon_data.c_meas.shape),
        dims=recon_data.c_meas.dims,
        coords=recon_data.c_meas.coords,
    )
    c_meas_shuffled = c_meas.isel(
        channel=rng.permutation(c_meas.sizes["channel"]), wavelength=[1, 0]
    ).transpose("wavelength", "channel")

    kwargs = dict(recon_mode=recon_mode, alpha_meas=1e-3, apply_c_meas=True)

    img_ref = _reconstruct_dequantified(
        dot.ImageRecon(recon_data.Adot, **kwargs), recon_data.y, c_meas
    )
    img_shuffled = _reconstruct_dequantified(
        dot.ImageRecon(recon_data.Adot, **kwargs), recon_data.y, c_meas_shuffled
    )
    xr.testing.assert_allclose(img_ref, img_shuffled)

    noise_ref = dot.ImageRecon(recon_data.Adot, **kwargs).get_image_noise(c_meas)
    noise_shuffled = dot.ImageRecon(recon_data.Adot, **kwargs).get_image_noise(
        c_meas_shuffled
    )
    xr.testing.assert_allclose(
        noise_ref.transpose("vertex", ...), noise_shuffled.transpose("vertex", ...)
    )


@pytest.mark.parametrize("recon_mode", ["mua", "conc"])
def test_image_recon_noise_matches_covariance_propagation(
    recon_data: ReconData, recon_mode
):
    """get_image_noise must equal diag(W C W^T) for diagonal C."""
    rng = np.random.default_rng(seed=4)

    c_meas = xr.DataArray(
        rng.uniform(0.5, 2.0, size=recon_data.c_meas.shape),
        dims=recon_data.c_meas.dims,
        coords=recon_data.c_meas.coords,
    )

    recon = dot.ImageRecon(
        recon_data.Adot, recon_mode=recon_mode, alpha_meas=1e-3, apply_c_meas=True
    )
    noise = recon.get_image_noise(c_meas)

    if recon_mode == "mua":
        for wl in recon_data.Adot.wavelength.values:
            W = recon._W.sel(wavelength=wl).transpose("vertex", "channel")
            C = np.diag(c_meas.sel(wavelength=wl).sel(channel=W.channel.values).values)
            expected = np.diag(W.values @ C @ W.values.T)
            np.testing.assert_allclose(noise.sel(wavelength=wl).values, expected)
    else:
        W = recon._W.transpose("flat_vertex", "flat_channel")
        c = [
            float(c_meas.sel(wavelength=wl, channel=ch))
            for wl, ch in zip(W.wavelength.values, W.channel.values)
        ]
        expected = np.diag(W.values @ np.diag(c) @ W.values.T)
        expected = expected.reshape(2, -1)  # (chromo, vertex)
        np.testing.assert_allclose(
            noise.transpose("chromo", "vertex").values, expected
        )


def test_image_recon_unknown_channel_raises(recon_data: ReconData):
    recon = dot.ImageRecon(recon_data.Adot, recon_mode="mua", alpha_meas=1e-6)

    y = recon_data.y.assign_coords(
        channel=["X" + c for c in recon_data.y.channel.values]
    )
    with pytest.raises(ValueError):
        recon.reconstruct(y)
@pytest.mark.parametrize("recon_mode", ["conc", "mua2conc"])
def test_image_noise_posterior_requires_lambda_R_conc(recon_data, recon_mode):
    def posterior(lambda_R_conc):
        recon = dot.ImageRecon(
            recon_data.Adot,
            recon_mode=recon_mode,
            alpha_meas=1e-6,
            alpha_spatial=1.0,
            apply_c_meas=True,
            lambda_R_conc=lambda_R_conc,
        )
        recon.reconstruct(recon_data.y, recon_data.c_meas)
        return recon.get_image_noise_posterior(recon_data.c_meas)

    with pytest.raises(ValueError, match="lambda_R_conc"):
        posterior(None)

    # the posterior variance is non-negative and scales with the prior variance
    noise1 = posterior(1.0).pint.to("molar**2").pint.dequantify()
    noise2 = posterior(2.0).pint.to("molar**2").pint.dequantify()
    assert (noise1 >= 0).all()
    np.testing.assert_allclose(noise2.values, 2 * noise1.values, rtol=1e-6)


def test_gaussian_sbf_downsample_mesh_uses_mask_positionally():
    from cedalion import units

    sbf = dot.GaussianSpatialBasisFunctions.__new__(
        dot.GaussianSpatialBasisFunctions
    )
    sbf.verbose = False

    mesh = xr.DataArray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dims=("label", "mni"),
        coords={"label": [0, 1, 2]},
        attrs={"units": "mm"},
    ).pint.quantify()

    # Mimic the scalp part of a sensitivity matrix: same positional length as
    # the scalp mesh, but global vertex labels instead of local surface labels.
    mask = xr.DataArray(
        [True, False, True],
        dims=("vertex",),
        coords={"vertex": [25000, 25001, 25002]},
    )

    result = sbf._downsample_mesh(
        mesh,
        threshold=0.5 * units.mm,
        mask=mask,
    )

    assert result.sizes["vertex"] == 2
    np.testing.assert_allclose(
        result.pint.dequantify().values,
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    )


def test_compute_lambda_R_indirect(recon_data: ReconData):
    """lambda_R_indirect scales the absorption prior to the concentration prior.

    Absorption at one wavelength is the sum over chromophores of extinction coefficient
    times concentration. For independent chromophores its variance is the sum of the
    squared extinction coefficients times the concentration variances.
    """
    lambda_R_conc = 1e-6
    recon = dot.ImageRecon(
        recon_data.Adot,
        recon_mode="mua",
        alpha_meas=1e-3,
        alpha_spatial=1e-2,
        lambda_R_conc=lambda_R_conc,
    )
    result = recon.compute_lambda_R_indirect()

    # independent reference implementation
    Adot = recon_data.Adot
    E = nirs.get_extinction_coefficients("prahl", Adot.wavelength.values)
    E = E.pint.dequantify().transpose("chromo", "wavelength").values

    def prior_R(A):  # A: (channel, vertex)
        B = (A**2).sum(axis=0)
        return 1.0 / (B + recon.alpha_spatial * B.max())

    A_stacked = fwm.ForwardModel.compute_stacked_sensitivity(Adot)
    R_direct = lambda_R_conc * prior_R(A_stacked.values)
    nv = Adot.sizes["vertex"]
    is_brain = Adot.is_brain.values
    R_max = np.array([R_direct[:nv][is_brain].max(), R_direct[nv:][is_brain].max()])

    expected = []
    for wl, E_wl in zip(Adot.wavelength.values, E.T):
        R_wl = prior_R(Adot.sel(wavelength=wl).transpose("channel", "vertex").values)
        expected.append((E_wl**2 @ R_max) / R_wl[is_brain].max())

    np.testing.assert_allclose(result.values, expected, rtol=1e-10)

    # without lambda_R_conc the scaling is 1 for every wavelength
    recon = dot.ImageRecon(recon_data.Adot, recon_mode="mua", alpha_meas=1e-3)
    np.testing.assert_array_equal(recon.compute_lambda_R_indirect().values, [1.0, 1.0])
