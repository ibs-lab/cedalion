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
