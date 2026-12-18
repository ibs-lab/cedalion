import numpy as np
import pint
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import cedalion.dataclasses as cdc
import cedalion.data
import cedalion.nirs


def test_get_extinction_coefficients_notexistant():
    wavelengths = [750, 850]

    with pytest.raises(ValueError):
        cedalion.nirs.get_extinction_coefficients("nonsupported spectrum", wavelengths)


def test_get_extinction_coefficients_prahl():
    wavelengths = [750, 850]
    E = cedalion.nirs.get_extinction_coefficients("prahl", wavelengths)

    assert "chromo" in E.dims
    assert "wavelength" in E.dims
    assert E.pint.units == pint.Unit("mm^-1 / M")

    assert (E.wavelength.values == wavelengths).all()


@pytest.fixture
def ts():
    return cdc.build_timeseries(
        np.asarray([[[10, 20, 30], [30, 20, 10]]]),
        dims=["channel", "wavelength", "time"],
        time=[1, 2, 3],
        channel=["S1D1"],
        value_units="mV",
        time_units="s",
        other_coords={"wavelength": [760.0, 850.0]},
    )


def test_int2od(ts):
    od = cedalion.nirs.cw.int2od(ts)
    assert od.pint.units == 1
    od = od.pint.dequantify()
    ch = "S1D1"
    assert_allclose(od.loc[ch, 760.0, :], [-np.log(0.5), -np.log(1.0), -np.log(1.5)])
    assert_allclose(od.loc[ch, 850.0, :], [-np.log(1.5), -np.log(1.0), -np.log(0.5)])


def test_od2int(ts):
    od, baseline = cedalion.nirs.cw.int2od(ts, return_baseline=True)
    amp = cedalion.nirs.cw.od2int(od, baseline=baseline)
    assert_allclose(ts, amp, rtol=1e-6, equal_nan=True)


def _dpf(value, wavelengths):
    """DPF of the same value at every wavelength; None for no pathlength correction."""
    if value is None:
        return None
    return xr.DataArray(
        [value] * len(wavelengths), dims="wavelength",
        coords={"wavelength": list(wavelengths)},
    )


@pytest.mark.parametrize(
    "dpf_value, conc_units",
    [(None, "micromolar * mm"), (1, "micromolar"), (6, "micromolar")],
)
@pytest.mark.parametrize("wavelengths", [(760.0, 850.0), (700, 900), (810, 820)])
def test_od2conc2od(dpf_value, conc_units, wavelengths):
    rec = cedalion.data.get_snirf_test_data()[0]

    amp = rec["amp"].assign_coords(wavelength=list(wavelengths))

    dpf = _dpf(dpf_value, wavelengths)

    od1 = cedalion.nirs.cw.int2od(amp)
    conc = cedalion.nirs.cw.od2conc(od1, rec.geo3d, dpf, "prahl")
    assert conc.pint.units == pint.Unit(conc_units)
    
    if dpf is None:
        od2 = cedalion.nirs.cw.conc2od(conc, rec.geo3d, dpf, "prahl", wavelengths=wavelengths)
    else:
        od2 = cedalion.nirs.cw.conc2od(conc, rec.geo3d, dpf, "prahl")

    assert od1.pint.units == od2.pint.units
    od1 = od1.pint.dequantify()
    od2 = od2.pint.dequantify()

    assert_allclose(
        od1.transpose("channel", "wavelength", "time"),
        od2.transpose("channel", "wavelength", "time"),
    )


@pytest.mark.parametrize("dpf_value", [1, 6])
def test_od2conc_without_dpf_is_concentration_times_pathlength(dpf_value):
    """With dpf None, the result is the concentration times distance and DPF."""
    rec = cedalion.data.get_snirf_test_data()[0]
    od = cedalion.nirs.cw.int2od(rec["amp"])
    dpf = _dpf(dpf_value, od.wavelength.values)

    conc_pathlength = cedalion.nirs.cw.od2conc(od, rec.geo3d, None, "prahl")
    conc = cedalion.nirs.cw.od2conc(od, rec.geo3d, dpf, "prahl")

    dists = cedalion.nirs.channel_distances(od, rec.geo3d).pint.to("mm")
    expected = (conc * dists * dpf_value).pint.to("micromolar * mm")
    assert_allclose(
        conc_pathlength.pint.dequantify().transpose("channel", "chromo", "time"),
        expected.pint.dequantify().transpose("channel", "chromo", "time"),
        rtol=1e-10,
    )


def test_od2conc_wavelength_mismatch():
    rec = cedalion.data.get_snirf_test_data()[0]
    od = cedalion.nirs.cw.int2od(rec["amp"])

    wl1, _ = od.wavelength.values
    wl3 = 999

    dpf = xr.DataArray([6, 6], dims="wavelength", coords={"wavelength": [wl1, wl3]})

    with pytest.raises(ValueError):
        cedalion.nirs.cw.od2conc(od, rec.geo3d, dpf, "prahl")
