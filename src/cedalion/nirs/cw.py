"""Functionality for continous wave NIRS."""

from __future__ import annotations

import numpy as np
import xarray as xr

import cedalion
import cedalion.data
import cedalion.typing as cdt
from cedalion import cite, validators, xrutils

from .common import channel_distances, get_extinction_coefficients


def int2od(amplitudes: cdt.NDTimeSeries, return_baseline: bool = False):
    """Calculate optical density from intensity amplitude data.

    Computes the log-ratio of intensity relative to its temporal mean, implementing
    the first step of the modified Beer-Lambert law
    (:cite:t:`Delpy1988`, :cite:t:`Villringer1997`).

    Args:
        amplitudes (xr.DataArray, (time, channel, *)): amplitude data.
        return_baseline (bool, optional): If True, also return the baseline data
            used for OD conversion (useful to get back to intensity). Defaults to False.

    Returns:
        od: (xr.DataArray, (time, channel,*): The optical density data.
        baseline: (xr.DataArray, (channel, *)): The intensity baseline data
            (average time series) used for conversion to OD.
    """
    cite("Delpy1988")
    cite("Villringer1997")
    # check negative values in amplitudes and issue an error if yes
    if np.any(amplitudes <= 0):
        raise AssertionError(
            "Error: DataArray contains negative values. Please fix, for example by "
            "setting them to NaN with "
            "'amplitudes = amplitudes.where(amplitudes >= 0, np.nan)'"
        )

    # calculate baseline
    baseline = amplitudes.mean("time")

    # conversion to optical density
    od = -np.log(amplitudes / baseline)

    if return_baseline:
        return od, baseline
    else:
        return od


def od2int(od: cdt.NDTimeSeries, baseline: cdt.NDTimeSeries):
    """Recover intensity amplitude data from optical density data.

    Args:
        od (xr.DataArray, (time, channel, *)): The optical density data.
        baseline (xr.DataArray, (channel, *)): The intensity baseline data
            (average time series) that was used for conversion to DO.

    Returns:
        amplitudes (xr.DataArray, (time, channel, *)): The amplitude data.
    """
    return baseline * np.exp(-od)


def od2conc(
    od: cdt.NDTimeSeries,
    geo3d: cdt.LabeledPoints,
    dpf: xr.DataArray | None,
    spectrum: str = "prahl",
):
    """Calculate concentration changes from optical density data.

    Applies the modified Beer-Lambert law (:cite:t:`Delpy1988`,
    :cite:t:`Villringer1997`) to convert optical density changes to haemoglobin
    concentration changes (HbO, HbR).

    Args:
        od (xr.DataArray, (channel, wavelength, *)): The optical density data array
        geo3d (xr.DataArray): The 3D coordinates of the optodes.
        dpf (xr.DataArray, (wavelength, *) or None): The differential pathlength factor.
        spectrum (str, optional): The type of spectrum to use for calculating extinction
            coefficients. Defaults to "prahl".

    Returns:
        conc (xr.DataArray, (channel, *)): A data array containing
        concentration changes by channel in micromolar. When the DPF is `None`,
        pathlength correction is skipped and the result is in
        micromolar * mm (concentration times pathlength).
    """
    cite("Delpy1988")
    cite("Villringer1997")

    validators.has_channel(od)
    validators.has_wavelengths(od)
    validators.has_positions(geo3d, npos=3)

    if dpf is not None:
        validators.has_wavelengths(dpf)
        if not np.all(sorted(od.wavelength.values) == sorted(dpf.wavelength.values)):
            raise ValueError("the wavelength coordinates of od and dpf do not match!")

    E = get_extinction_coefficients(spectrum, od.wavelength)

    Einv = xrutils.pinv(E)

    dists = channel_distances(od, geo3d)
    dists = dists.pint.to("mm")

    if dpf is None:
        conc = xr.dot(Einv, od, dim=["wavelength"])
        conc = conc.pint.to("micromolar * mm")
    else:
        conc = xr.dot(Einv, od / (dists * dpf), dim=["wavelength"])
        conc = conc.pint.to("micromolar")

    conc = conc.pint.quantify({"time": od.time.attrs["units"]})  # got lost in xr.dot
    conc = conc.rename("concentration")

    return conc


def conc2od(
    conc: cdt.NDTimeSeries,
    geo3d: cdt.LabeledPoints,
    dpf: xr.DataArray | None,
    spectrum: str = "prahl",
    wavelengths : list | None = None,
):
    """Calculate optical density data from concentration changes.

    Args:
        conc (xr.DataArray, (channel, *)): The concentration changes by channel.
            When the DPF value is None, expects concentration times pathlength
            (e.g. micromolar * mm); otherwise expects concentration (e.g. micromolar).
        geo3d (xr.DataArray): The 3D coordinates of the optodes.
        dpf (xr.DataArray, (wavelength, *) or None): The differential pathlength factor.
        spectrum (str, optional): The type of spectrum to use for calculating extinction
            coefficients. Defaults to "prahl".
        wavelengths (list or None): If dpf is None assign these wavelength coordinates.
            Otherwise od wavelengths are adopted from dpf's coordinates and this
            parameter is ignored.

    Returns:
        od (xr.DataArray, (channel, wavelength, *)): A data array containing
            optical density data.
    """

    # Get the extinction coefficients for the chosen spectrum
    if dpf is None:
        if wavelengths is None:
            raise ValueError("When dpf is None, wavelengths must be provided")
        else:
            wavelengths = np.asarray(wavelengths, dtype=float)
    else:
        wavelengths = dpf.wavelength.values.astype(float)

    E = cedalion.nirs.get_extinction_coefficients(spectrum, wavelengths)

    # Calculate distances between optodes for each channel
    dists = cedalion.nirs.channel_distances(conc, geo3d)
    dists = dists.pint.to("mm")
    if dpf is None:
        conc = conc.pint.to("molar * mm")
        od = xr.dot(E, conc, dim=["chromo"])
    else:
        conc = conc.pint.to("molar")
        od = xr.dot(E, conc, dim=["chromo"]) * (dists * dpf)

    od = od.rename("optical_density")

    if "time" in od.dims:
        od = od.pint.quantify({"time": "s"})

    return od


def beer_lambert(
    amplitudes: cdt.NDTimeSeries,
    geo3d: cdt.LabeledPoints,
    dpf: xr.DataArray | None,
    spectrum: str = "prahl",
):
    """Calculate concentration changes from amplitude via the modified Beer-Lambert law.

    Convenience wrapper combining :func:`int2od` and :func:`od2conc`. Implements the
    modified Beer-Lambert law (:cite:t:`Delpy1988`, :cite:t:`Villringer1997`).

    Args:
        amplitudes (xr.DataArray, (channel, wavelength, *)): The input data array
            containing the raw intensities.
        geo3d (xr.DataArray): The 3D coordinates of the optodes.
        dpf (xr.DataArray, (wavelength,*) or None): The differential pathlength factors.
        spectrum (str, optional): The type of spectrum to use for calculating extinction
            coefficients. Defaults to "prahl".

    Returns:
        conc (xr.DataArray, (channel, *)): A data array containing
            concentration changes according to the modified Beer-Lambert law.
    """
    cite("Delpy1988")
    cite("Villringer1997")

    # calculate optical densities
    od = int2od(amplitudes)
    # calculate concentrations
    conc = od2conc(od, geo3d, dpf, spectrum)

    return conc


