"""Workflow-callable DOT processing steps."""

import dataclasses
import gzip
import json
import shutil
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
import scipy.io
import scipy.sparse
import scipy.spatial
import statsmodels.api as sm
import trimesh
import xarray as xr
from scipy.ndimage import map_coordinates
from statsmodels.stats.multitest import fdrcorrection

import cedalion.dataclasses as cdc
import cedalion.io
import cedalion.io.bids
import cedalion.typing as cdt
from cedalion import xrutils
from cedalion.dot.forward_model import ForwardModel
from cedalion.dot.head_model import (
    TwoSurfaceHeadModel,
    get_standard_headmodel,
)
from cedalion.dot.image_recon import (
    GaussianSpatialBasisFunctions,
    ImageRecon,
    estimate_alpha_meas,
)
from cedalion.dot.utils import mni305_to_mni152
from cedalion.geometry.landmarks import LandmarksBuilder1010
from cedalion.geometry.meshing import parcel_aware_voxels_to_vertices_map
from cedalion.io.anatomy import HEADMODEL_MANIFEST, read_parcellations
from cedalion.io.forward_model import load_Adot
from cedalion.io.probe_geometry import read_mrk_json, save_mrk_json
from cedalion.sigproc.quality import measurement_variance
from cedalion.vis.blocks import plot_surface
from cedalion.physunits import parse_quantity


STANDARD_HEAD_MODELS = ("colin27", "icbm152")

# key in a registered probe's _coordsystem.json under which register_probe stores
# the head model and its transformation into the probe's coordinate system
REGISTRATION_FIELD = "CedalionHeadModel"


def _load_head_model(head_model: str | Path) -> TwoSurfaceHeadModel:
    """Load a two-surface head model.

    Args:
        head_model: Either the name of a standard head model (``"colin27"`` or
            ``"icbm152"``) or the path to a ``headmodel_manifest.json`` or to the
            folder containing it.

    Returns:
        The head model in voxel space (``ijk``).
    """
    if head_model in STANDARD_HEAD_MODELS:
        return get_standard_headmodel(head_model)

    fname = Path(head_model)
    if fname.is_dir():
        fname = fname / HEADMODEL_MANIFEST

    return TwoSurfaceHeadModel.from_manifest(fname)


def _auto_initial_align_mode(
    geo3d: cdt.LabeledPoints, landmarks: cdt.LabeledPoints
) -> str:
    """Pick the landmark-based alignment by the number of landmarks shared."""
    n_common = len(geo3d.points.common_labels(landmarks))

    if n_common > 3:
        return "general"
    elif n_common == 3:
        return "trans_rot_isoscale"
    else:
        return "identity"


def register_probe(
    input_snirf: str | Path,
    output_optodes: str | Path,
    head_model: str | Path = "colin27",
    method: str = "snap",
    initial_align_mode: str = "auto",
    scale_to: str | None = None,
    circumference: str | None = None,
    nz_cz_iz: str | None = None,
    lpa_cz_rpa: str | None = None,
    timeseries: str = "amp",
) -> None:
    """Register a probe to the scalp of a head model.

    The probe is moved onto the scalp in a coordinate system ``X`` in which the
    registered head model is defined:

    - ``scale_to=None``: the head model is not changed and ``X`` is its RAS space.
      The probe is transformed into it by a landmark-based alignment.
    - ``scale_to="landmarks"``: the head model is fitted to the probe's landmarks
      (:meth:`TwoSurfaceHeadModel.scale_to_landmarks`) and ``X`` is the probe's
      coordinate system.
    - ``scale_to="headsize"``: the head model is scaled to the head size measurements
      (:meth:`TwoSurfaceHeadModel.scale_to_headsize`) and ``X`` is ``"ellipsoid"``.
      The probe is transformed into it by a landmark-based alignment.

    In all cases the head model is related to ``X`` by an affine transformation of
    its voxel space. The registered probe is written as BIDS ``*_optodes.tsv``,
    ``*_coordsystem.json`` and ``*_channels.tsv``. The coordinate system file
    additionally stores the head model specification and the transformation from
    voxel space into ``X`` under the key ``"CedalionHeadModel"``, from which
    subsequent steps reconstruct the registered head model.

    Args:
        input_snirf: SNIRF file providing the probe geometry (``geo3d``) and the
            measurement list.
        output_optodes: Output BIDS ``*_optodes.tsv``.
        head_model: Head model specification (see :func:`_load_head_model`).
        method: ``"snap"`` projects each optode onto its nearest scalp vertex.
            ``"spring_relax"`` preserves the probe geometry by spring relaxation
            (:meth:`TwoSurfaceHeadModel.align_and_relax_to_scalp`).
        initial_align_mode: Landmark-based alignment of the probe before it is
            moved onto the scalp. One of ``"general"``, ``"trans_rot_isoscale"``,
            ``"identity"`` and, for ``"spring_relax"``, ``"trans_rot"``. ``"auto"``
            selects ``"general"`` if the probe shares more than three landmarks
            with the head model, ``"trans_rot_isoscale"`` for three shared
            landmarks and otherwise ``"identity"``, which assumes that the probe is
            already given in the head model's coordinate system. With
            ``scale_to="landmarks"`` the mode is also used to fit the head model.
        scale_to: ``None``, ``"landmarks"`` or ``"headsize"``, see above.
        circumference: Head circumference, e.g. ``"56 cm"``.
            Required for ``scale_to="headsize"``.
        nz_cz_iz: Distance from nasion over Cz to inion.
            Required for ``scale_to="headsize"``.
        lpa_cz_rpa: Distance from left over Cz to right preauricular point.
            Required for ``scale_to="headsize"``.
        timeseries: Time series in the SNIRF file that defines the channels.
    """
    output_optodes = Path(output_optodes)
    output_optodes.parent.mkdir(parents=True, exist_ok=True)

    rec = cedalion.io.read_snirf(input_snirf)[0]
    geo3d = rec.geo3d
    meas_list = rec._measurement_lists[timeseries]

    head_ijk = _load_head_model(head_model)

    if initial_align_mode == "auto":
        initial_align_mode = _auto_initial_align_mode(geo3d, head_ijk.landmarks)

    if scale_to is None:
        head = head_ijk.apply_transform(head_ijk.t_ijk2ras)
    elif scale_to == "landmarks":
        if initial_align_mode not in ("general", "trans_rot_isoscale"):
            raise ValueError(
                "scale_to='landmarks' requires initial_align_mode 'general' or "
                "'trans_rot_isoscale' and at least three landmarks shared with the "
                "head model."
            )
        head = head_ijk.scale_to_landmarks(
            geo3d[geo3d.type == cdc.PointType.LANDMARK], mode=initial_align_mode
        )
    elif scale_to == "headsize":
        if None in (circumference, nz_cz_iz, lpa_cz_rpa):
            raise ValueError(
                "scale_to='headsize' requires circumference, nz_cz_iz and lpa_cz_rpa."
            )
        head = head_ijk.scale_to_headsize(
            parse_quantity(circumference),
            parse_quantity(nz_cz_iz),
            parse_quantity(lpa_cz_rpa),
        )
    else:
        raise ValueError("scale_to must be None, 'landmarks' or 'headsize'.")

    if method == "snap":
        geo3d = head.align_and_snap_to_scalp(geo3d, mode=initial_align_mode)
    elif method == "spring_relax":
        geo3d, _ = head.align_and_relax_to_scalp(
            geo3d, meas_list, initial_align_mode=initial_align_mode
        )
    else:
        raise ValueError("method must be either 'snap' or 'spring_relax'.")

    t_ijk2crs = head.t_ijk2ras.pint.to("mm").pint.dequantify()

    cedalion.io.bids.export_to_bids_probe(
        output_optodes,
        geo3d,
        meas_list,
        units="mm",
        processing_description="surface_projection",
        extra_fields={
            REGISTRATION_FIELD: {
                "head_model": str(head_model),
                "crs": head.crs,
                "units": "mm",
                "t_ijk2crs": t_ijk2crs.values.tolist(),
            }
        },
    )


def _load_registered_probe(
    input_optodes: str | Path,
    head_model: str | Path,
) -> tuple[TwoSurfaceHeadModel, cdt.LabeledPoints, pd.DataFrame]:
    """Load a probe written by :func:`register_probe` and its registered head model.

    Returns:
        A tuple of the head model and the probe geometry, both in the probe's
        coordinate system, and the measurement list.
    """
    coordsystem_fname = cedalion.io.bids.bids_sibling(input_optodes, "coordsystem.json")
    with open(coordsystem_fname) as fin:
        registration = json.load(fin).get(REGISTRATION_FIELD)

    if registration is None:
        raise ValueError(
            f"{coordsystem_fname} contains no '{REGISTRATION_FIELD}' entry. "
            "Register the probe with register_probe first."
        )

    if registration["head_model"] != str(head_model):
        warnings.warn(
            f"The probe was registered to head model {registration['head_model']!r} "
            f"but head model {str(head_model)!r} is used."
        )

    geo3d, meas_list = cedalion.io.bids.load_from_bids_probe(input_optodes)
    geo3d = geo3d.points.set_crs(registration["crs"])

    t_ijk2crs = cdc.affine_transform_from_numpy(
        np.asarray(registration["t_ijk2crs"]),
        from_crs="ijk",
        to_crs=registration["crs"],
        from_units="1",
        to_units=registration["units"],
    )

    # replace() avoids modifying cached standard head models
    head_ijk = dataclasses.replace(
        _load_head_model(head_model),
        t_ijk2ras=t_ijk2crs,
        t_ras2ijk=xrutils.pinv(t_ijk2crs),
    )

    return head_ijk.apply_transform(t_ijk2crs), geo3d, meas_list


def sensitivity(
    input_optodes: str | Path,
    output_fluence: str | Path,
    output_sensitivity: str | Path,
    head_model: str | Path = "colin27",
    method: str = "nirfaster",
) -> None:
    """Compute fluence and sensitivity for a two-surface head model.

    The probe geometry and measurement list are taken from a probe registered with
    :func:`register_probe`, which also defines how the head model is scaled and
    aligned. Fluence is simulated for every optode and wavelength and then combined
    into the sensitivity matrix (Jacobian) via the adjoint method.

    Args:
        input_optodes: BIDS ``*_optodes.tsv`` written by :func:`register_probe`.
        output_fluence: Output HDF5 file storing the per-optode fluence.
        output_sensitivity: Output NetCDF file storing the sensitivity matrix.
        head_model: Head model specification (see :func:`_load_head_model`). Must
            be the head model the probe was registered to.
        method: Monte Carlo package used for the fluence simulation. Either
            ``"nirfaster"`` or ``"mcx"``.
    """
    output_fluence = Path(output_fluence)
    output_sensitivity = Path(output_sensitivity)
    output_fluence.parent.mkdir(parents=True, exist_ok=True)
    output_sensitivity.parent.mkdir(parents=True, exist_ok=True)

    head, geo3d, meas_list = _load_registered_probe(input_optodes, head_model)

    fwm = ForwardModel(head, geo3d, meas_list)

    if method == "nirfaster":
        fwm.compute_fluence_nirfaster(output_fluence)
    elif method == "mcx":
        fwm.compute_fluence_mcx(output_fluence)
    else:
        raise ValueError("method must be either 'nirfaster' or 'mcx'")

    fwm.compute_sensitivity(output_fluence, output_sensitivity)


def image_reconstruction(
    input_snirf: str | Path,
    input_sensitivity: str | Path,
    output_image: str | Path,
    timeseries: str = "od",
    alpha_meas: float | None = None,
    alpha_meas_k: float = 0.01,
    alpha_spatial: float | None = 0.001,
    lambda_R_conc: float | None = None,
    apply_c_meas: bool = True,
    recon_mode: str = "mua2conc",
    brain_only: bool = False,
    spatial_basis_functions: dict | None = None,
    dOD_thresh: float = 0.001,
    restrict_to_sensitive_parcels: bool = False,
    head_model: str | Path = "colin27",
    input_optodes: str | Path | None = None,
    output_noise: str | Path | None = None,
    noise_method: str = "posterior",
    c_meas_min: float | None = None,
) -> None:
    """Reconstruct a brain time series in image space.

    Measurement variance is estimated from the optical-density time series. Channels
    removed during preprocessing are also removed from the sensitivity matrix used for
    reconstruction and are treated as dropped when determining spatial sensitivity. If
    parcel labels are present and ``restrict_to_sensitive_parcels`` is set to True,
    insufficiently sensitive parcels are removed. Head models without parcel labels are
    reconstructed in vertex space without parcel filtering.

    ``head_model`` (see :func:`_load_head_model`) is only used to construct the
    ``spatial_basis_functions``, a configuration dictionary with ``type="gaussian"``
    and the keyword arguments of :class:`GaussianSpatialBasisFunctions`. If
    ``input_optodes``, the probe registration used to compute the sensitivity matrix
    (see :func:`register_probe`), is given, the basis functions are constructed on the
    registered (e.g. scaled) head model. Otherwise the unregistered head model is used.

    If ``output_noise`` is given, the variance of the reconstructed image is
    estimated from the measurement variance and saved to this file. ``noise_method``
    selects :meth:`ImageRecon.get_image_noise_posterior` (``"posterior"``) or
    :meth:`ImageRecon.get_image_noise` (``"measurement"``). The variance is
    time-independent and covers the same vertices as the image.

    ``c_meas_min`` sets a lower bound for the measurement variance (in OD²), so that
    channels with an implausibly low variance do not dominate the reconstruction
    and the noise estimate.
    """
    if noise_method not in ("posterior", "measurement"):
        raise ValueError("noise_method must be either 'posterior' or 'measurement'.")

    output_image = Path(output_image)
    output_image.parent.mkdir(parents=True, exist_ok=True)

    rec = cedalion.io.read_snirf(input_snirf)[0]
    y = rec[timeseries]

    sensitivity = load_Adot(input_sensitivity)

    # Preserve stable head-model vertex identifiers through reconstruction and
    # subsequent brain/parcel filtering.
    if "vertex" not in sensitivity.coords:
        sensitivity = sensitivity.assign_coords(
            vertex=range(sensitivity.sizes["vertex"])
        )

    # Preprocessing may physically remove bad channels. Determine those channels
    # from the difference between the forward model and the retained OD data.
    retained_channels = set(y.channel.values)
    dropped_channels = [
        channel
        for channel in sensitivity.channel.values
        if channel not in retained_channels
    ]

    # Determine which parcels remain sufficiently sensitive after channel
    # pruning when the head model provides a parcellation. Individualized head
    # models without parcel labels can still be reconstructed in vertex space.
    sensitive_parcels = None
    if "parcel" in sensitivity.coords:
        _, parcel_mask = ForwardModel.parcel_sensitivity(
            sensitivity,
            chan_droplist=dropped_channels,
            dOD_thresh=dOD_thresh,
        )
        sensitive_parcels = parcel_mask.where(
            parcel_mask, drop=True
        ).parcel.values.tolist()

        if not sensitive_parcels:
            raise ValueError("No sufficiently sensitive parcels remain.")

    # Keep the sensitivity matrix and measurement data on exactly the same
    # channel axis. The sensitivity ordering is used for both.
    common_channels = [
        channel
        for channel in sensitivity.channel.values
        if channel in retained_channels
    ]

    if not common_channels:
        raise ValueError(
            "No channels are shared by the optical-density data and "
            "the sensitivity matrix."
        )

    sensitivity_recon = sensitivity.sel(channel=common_channels)
    y = y.sel(channel=common_channels)

    # ImageRecon expects the diagonal measurement variance for this path.
    c_meas = measurement_variance(y, calc_covariance=False)

    if c_meas_min is not None:
        c_meas_units = c_meas.pint.units
        c_meas = c_meas.pint.dequantify().clip(min=c_meas_min)
        if c_meas_units is not None:
            c_meas = c_meas.pint.quantify(c_meas_units)

    if alpha_meas is None:
        alpha_meas = float(
            estimate_alpha_meas(
                c_meas.pint.dequantify().values,
                K=alpha_meas_k,
            )
        )

    sbf = None
    if spatial_basis_functions is not None:
        sbf_config = spatial_basis_functions.copy()
        sbf_type = sbf_config.pop("type", None)

        if sbf_type != "gaussian":
            raise ValueError(
                "Unsupported spatial basis function type: "
                f"{sbf_type!r}. Currently supported: 'gaussian'."
            )

        if input_optodes is not None:
            head, _, _ = _load_registered_probe(input_optodes, head_model)
        else:
            head_ijk = _load_head_model(head_model)
            head = head_ijk.apply_transform(head_ijk.t_ijk2ras)

        for key in (
            "threshold_brain",
            "threshold_scalp",
            "sigma_brain",
            "sigma_scalp",
        ):
            sbf_config[key] = parse_quantity(sbf_config[key])

        sbf = GaussianSpatialBasisFunctions(
            head,
            sensitivity_recon,
            **sbf_config,
        )

    recon = ImageRecon(
        sensitivity_recon,
        brain_only=brain_only,
        recon_mode=recon_mode,
        spatial_basis_functions=sbf,
        alpha_meas=alpha_meas,
        alpha_spatial=alpha_spatial,
        lambda_R_conc=lambda_R_conc,
        apply_c_meas=apply_c_meas,
    )

    def restrict(image: xr.DataArray) -> xr.DataArray:
        if restrict_to_sensitive_parcels:
            image = image.where(image.is_brain, drop=True)
            if sensitive_parcels is not None:
                image = image.where(image.parcel.isin(sensitive_parcels), drop=True)
        return image

    result = restrict(recon.reconstruct(y, c_meas=c_meas))

    if output_noise is not None:
        output_noise = Path(output_noise)
        output_noise.parent.mkdir(parents=True, exist_ok=True)

        if noise_method == "posterior":
            noise = recon.get_image_noise_posterior(c_meas)
        else:
            noise = recon.get_image_noise(c_meas)

        restrict(noise).pint.dequantify().to_netcdf(output_noise)

    result = result.pint.dequantify()
    if "units" in y.time.attrs:
        result.time.attrs["units"] = str(y.time.attrs["units"])

    result.to_netcdf(output_image)


def image_blockaverage(
    input_image: str | Path,
    input_snirf: str | Path,
    output_image: str | Path,
    t_pre,
    t_post,
    trial_types: list[str] | None = None,
) -> None:
    """Calculate a baseline-corrected block average in DOT image space.

    The reconstructed image supplies the chromophore-by-vertex time series.
    Stimulus timing is read from the corresponding SNIRF recording.

    Args:
        input_image: Reconstructed image-space NetCDF file.
        input_snirf: SNIRF file containing stimulus timing.
        output_image: Output NetCDF containing the image-space block average.
        t_pre: Time before stimulus onset included in each epoch.
        t_post: Time after stimulus onset included in each epoch.
        trial_types: Trial types to include. If None, use all available types.
    """
    output_image = Path(output_image)
    output_image.parent.mkdir(parents=True, exist_ok=True)

    t_pre = parse_quantity(t_pre)
    t_post = parse_quantity(t_post)

    rec = cedalion.io.read_snirf(input_snirf)[0]
    image = xr.load_dataarray(input_image)

    time_units = image.time.attrs.get("units")
    if time_units is None:
        time_units = rec["amp"].time.attrs.get("units")
        if time_units is not None:
            image.time.attrs["units"] = str(time_units)

    if time_units is None:
        raise ValueError(
            "No time units found in either the reconstructed image "
            "or the input SNIRF recording."
        )

    image = image.pint.quantify()

    available_trial_types = set(rec.stim.trial_type)

    if trial_types is None:
        selected_trials = sorted(available_trial_types)
    else:
        missing_trial_types = sorted(set(trial_types) - available_trial_types)
        if missing_trial_types:
            raise ValueError(
                "Requested trial types not found in input recording: "
                f"{missing_trial_types}"
            )
        selected_trials = sorted(set(trial_types))

    epochs = image.cd.to_epochs(
        rec.stim,
        selected_trials,
        before=t_pre,
        after=t_post,
    )

    baseline = epochs.sel(reltime=(epochs.reltime < 0)).mean("reltime")
    epochs = epochs - baseline

    blockaverage = epochs.groupby("trial_type").mean("epoch")

    blockaverage = blockaverage.pint.dequantify()
    blockaverage.reltime.attrs["units"] = str(time_units)
    blockaverage.to_netcdf(output_image)


def image_parcel_average(
    input_image: str | Path,
    output_image: str | Path,
) -> None:
    """Average image-space block averages within anatomical parcels.

    Vertices are grouped by their ``parcel`` coordinate. All other dimensions,
    such as trial type, chromophore, and relative time, are preserved.

    Args:
        input_image: Image-space block-average NetCDF file.
        output_image: Output NetCDF containing parcel-averaged time courses.
    """
    output_image = Path(output_image)
    output_image.parent.mkdir(parents=True, exist_ok=True)

    image = xr.load_dataarray(input_image)

    if "vertex" not in image.dims:
        raise ValueError("Input image does not contain a 'vertex' dimension.")

    if "parcel" not in image.coords:
        raise ValueError("Input image does not contain a 'parcel' coordinate.")

    parcel_average = image.groupby("parcel").mean("vertex")
    parcel_average.to_netcdf(output_image)


def image_group_average(
    input_images: list[str | Path],
    output_image: str | Path,
) -> None:
    """Average parcel-level image-space responses across input images.

    Parcel coordinates are aligned by label using their union. Parcels missing
    from an input are represented as NaN and therefore do not contribute to
    that parcel's mean. The output also stores the number of contributing
    inputs for every data point.

    Args:
        input_images: Parcel-average NetCDF files to combine.
        output_image: Output NetCDF containing group mean and sample counts.
    """
    if not input_images:
        raise ValueError("At least one input image is required.")

    output_image = Path(output_image)
    output_image.parent.mkdir(parents=True, exist_ok=True)

    images = [xr.load_dataarray(fname) for fname in input_images]

    for image in images:
        if "parcel" not in image.dims:
            raise ValueError("All input images must contain a 'parcel' dimension.")

    reference = images[0]
    reference_dims = tuple(dim for dim in reference.dims if dim != "parcel")

    for image in images[1:]:
        image_dims = tuple(dim for dim in image.dims if dim != "parcel")
        if image_dims != reference_dims:
            raise ValueError(
                "All input images must have the same non-parcel dimensions."
            )

        for dim in reference_dims:
            if not image[dim].equals(reference[dim]):
                raise ValueError(f"Input images have mismatched '{dim}' coordinates.")

    aligned = xr.align(*images, join="outer")
    stacked = xr.concat(aligned, dim="run")

    group_mean = stacked.mean("run", skipna=True)
    sample_count = stacked.notnull().sum("run")

    squared_deviation_sum = ((stacked - group_mean) ** 2).sum("run", skipna=True)

    group_sem = (squared_deviation_sum / (sample_count * (sample_count - 1))) ** 0.5
    group_sem = group_sem.where(sample_count >= 2)

    group_mean.attrs = images[0].attrs.copy()
    group_sem.attrs = images[0].attrs.copy()

    if "reltime" in group_mean.coords:
        group_mean.reltime.attrs = images[0].reltime.attrs.copy()

    result = xr.Dataset(
        {
            "mean": group_mean,
            "sem": group_sem,
            "n": sample_count,
        }
    )

    result.to_netcdf(output_image)


def image_group_average_visualization(
    input_image: str | Path,
    output_figure: str | Path,
    trial_type: str,
) -> None:
    """Plot group-average parcel responses as compact heatmaps.

    Parcels are sorted by peak absolute post-stimulus HbO response. Individual
    parcel labels are hidden so the figure remains readable when many parcels
    are present.

    Args:
        input_image: Group-average NetCDF file produced by
            :func:`image_group_average`.
        output_figure: Output PNG filename.
        trial_type: Trial type to visualize.
    """
    output_figure = Path(output_figure)
    output_figure.parent.mkdir(parents=True, exist_ok=True)

    group = xr.load_dataset(input_image)

    if "mean" not in group:
        raise ValueError("Group-average input must contain a 'mean' variable.")

    mean = group["mean"]

    required_dims = {"trial_type", "chromo", "parcel", "reltime"}
    missing_dims = required_dims - set(mean.dims)
    if missing_dims:
        raise ValueError(
            f"Group-average mean is missing required dimensions: {sorted(missing_dims)}"
        )

    if trial_type not in mean.trial_type.values:
        raise ValueError(f"Trial type {trial_type!r} is not present in group average.")

    mean = mean.sel(trial_type=trial_type)

    available_chromos = mean.chromo.values.tolist()
    chromos = [chromo for chromo in ("HbO", "HbR") if chromo in available_chromos]
    if not chromos:
        chromos = available_chromos

    sort_chromo = "HbO" if "HbO" in available_chromos else chromos[0]
    sort_data = mean.sel(chromo=sort_chromo).transpose(
        "parcel",
        "reltime",
    )

    if np.any(sort_data.reltime.values >= 0):
        sort_data = sort_data.sel(reltime=slice(0, None))

    sort_metric = np.nanmax(
        np.abs(sort_data.values),
        axis=1,
    )
    sort_metric = np.where(
        np.isfinite(sort_metric),
        sort_metric,
        -np.inf,
    )
    order = np.argsort(sort_metric)[::-1]

    mean = mean.isel(parcel=order)
    n_parcels = mean.sizes["parcel"]

    finite = mean.values[np.isfinite(mean.values)]
    if finite.size:
        limit = float(np.nanpercentile(np.abs(finite), 99))
        if not np.isfinite(limit) or limit == 0:
            limit = float(np.nanmax(np.abs(finite)))
    else:
        limit = 1.0

    if not np.isfinite(limit) or limit == 0:
        limit = 1.0

    reltime = np.asarray(mean.reltime.values, dtype=float)

    fig, axes = plt.subplots(
        len(chromos),
        1,
        figsize=(10, max(5.0, 2.5 * len(chromos))),
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )

    image_artist = None

    for ax, chromo in zip(axes[:, 0], chromos, strict=True):
        values = np.asarray(
            mean.sel(chromo=chromo).transpose("parcel", "reltime").values,
            dtype=float,
        )

        image_artist = ax.imshow(
            values,
            aspect="auto",
            origin="upper",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=(
                float(reltime[0]),
                float(reltime[-1]),
                n_parcels,
                0,
            ),
        )

        ax.axvline(0.0, linestyle="--", linewidth=1.5)
        ax.set_title(str(chromo))
        ax.set_ylabel(f"Parcels (n={n_parcels})")
        ax.set_yticks([])

    time_units = mean.reltime.attrs.get("units")
    xlabel = "Relative time"
    if time_units is not None:
        xlabel += f" ({time_units})"
    axes[-1, 0].set_xlabel(xlabel)

    fig.suptitle(f"Group average: {trial_type}")

    if image_artist is not None:
        data_units = mean.attrs.get("units")
        colorbar = fig.colorbar(
            image_artist,
            ax=axes[:, 0].tolist(),
            shrink=0.9,
            pad=0.02,
        )

        label = "Group mean"
        if data_units is not None:
            label += f" ({data_units})"
        colorbar.set_label(label)

    fig.savefig(output_figure, dpi=150, bbox_inches="tight")
    plt.close(fig)


def image_feature(
    input_image: str | Path,
    input_snirf: str | Path,
    output_feature: str | Path,
    t_pre,
    t_post,
    feature: str,
    baseline_window: list,
    activity_window: list,
    trial_types: list[str] | None = None,
) -> None:
    """Extract epoch-level image-space parcel features.

    Epochs are baseline-corrected before feature extraction. Individual epochs
    are preserved so downstream statistical tests can operate across trials.

    Currently supported features:
        ``auc_diff``: AUC(HbO - HbR) in the activity window minus the
        corresponding AUC in the baseline window.
    """
    output_feature = Path(output_feature)
    output_feature.parent.mkdir(parents=True, exist_ok=True)

    t_pre = parse_quantity(t_pre)
    t_post = parse_quantity(t_post)

    rec = cedalion.io.read_snirf(input_snirf)[0]
    image = xr.load_dataarray(input_image)

    time_units = image.time.attrs.get("units")
    if time_units is None:
        time_units = rec["amp"].time.attrs.get("units")
        if time_units is not None:
            image.time.attrs["units"] = str(time_units)

    if time_units is None:
        raise ValueError(
            "No time units found in either the reconstructed image "
            "or the input SNIRF recording."
        )

    if "vertex" not in image.dims:
        raise ValueError("Input image does not contain a 'vertex' dimension.")

    if "parcel" not in image.coords:
        raise ValueError("Input image does not contain a 'parcel' coordinate.")

    image = image.pint.quantify()

    # Reduce to parcels before epoching to avoid constructing very large
    # epoch-by-vertex arrays.
    image = image.groupby("parcel").mean("vertex")

    available_trial_types = set(rec.stim.trial_type)

    if trial_types is None:
        selected_trials = sorted(available_trial_types)
    else:
        missing_trial_types = sorted(set(trial_types) - available_trial_types)
        if missing_trial_types:
            raise ValueError(
                "Requested trial types not found in input recording: "
                f"{missing_trial_types}"
            )
        selected_trials = sorted(set(trial_types))

    epochs = image.cd.to_epochs(
        rec.stim,
        selected_trials,
        before=t_pre,
        after=t_post,
    )

    # Baseline-correct each epoch using the pre-stimulus interval.
    baseline = epochs.sel(reltime=(epochs.reltime < 0)).mean("reltime")
    epochs = epochs - baseline

    baseline_start = parse_quantity(baseline_window[0]).to(time_units).magnitude
    baseline_stop = parse_quantity(baseline_window[1]).to(time_units).magnitude
    activity_start = parse_quantity(activity_window[0]).to(time_units).magnitude
    activity_stop = parse_quantity(activity_window[1]).to(time_units).magnitude

    if feature != "auc_diff":
        raise ValueError(
            f"Unsupported image feature: {feature!r}. Currently supported: 'auc_diff'."
        )

    required_chromos = {"HbO", "HbR"}
    if "chromo" not in epochs.dims or not required_chromos.issubset(
        set(epochs.chromo.values)
    ):
        raise ValueError("Feature 'auc_diff' requires HbO and HbR chromophores.")

    chromo_diff = epochs.sel(chromo="HbO") - epochs.sel(chromo="HbR")
    chromo_diff = chromo_diff.pint.dequantify()

    baseline_auc = chromo_diff.sel(
        reltime=slice(baseline_start, baseline_stop)
    ).integrate("reltime")

    activity_auc = chromo_diff.sel(
        reltime=slice(activity_start, activity_stop)
    ).integrate("reltime")

    result = activity_auc - baseline_auc

    data_units = chromo_diff.attrs.get("units")
    if data_units is not None:
        result.attrs["units"] = f"{data_units} * {time_units}"

    result.to_netcdf(output_feature)


def image_statistics(
    input_feature: str | Path,
    output_statistics: str | Path,
    alpha: float = 0.05,
    fdr_method: str = "indep",
) -> None:
    """Run epoch-level one-sample tests and parcel-wise FDR correction.

    For every trial type and parcel, an intercept-only OLS model tests whether
    the mean epoch-level feature differs from zero. Benjamini-Hochberg FDR
    correction is then applied across parcels separately for each trial type.

    Args:
        input_feature: Epoch-level parcel feature NetCDF file.
        output_statistics: Output NetCDF containing t-values, raw p-values,
            FDR-adjusted p-values, rejection masks, and valid epoch counts.
        alpha: Target false-discovery rate.
        fdr_method: Method passed to ``statsmodels.stats.multitest.fdrcorrection``.
            ``"indep"`` gives Benjamini-Hochberg correction and ``"negcorr"``
            gives Benjamini-Yekutieli correction.
    """
    output_statistics = Path(output_statistics)
    output_statistics.parent.mkdir(parents=True, exist_ok=True)

    feature = xr.load_dataarray(input_feature)

    if "epoch" not in feature.dims:
        raise ValueError("Input feature must contain an 'epoch' dimension.")

    if "parcel" not in feature.dims:
        raise ValueError("Input feature must contain a 'parcel' dimension.")

    if "trial_type" not in feature.coords or feature.trial_type.dims != ("epoch",):
        raise ValueError(
            "Input feature must contain a 'trial_type' coordinate "
            "on the 'epoch' dimension."
        )

    if fdr_method not in {"indep", "negcorr"}:
        raise ValueError("fdr_method must be either 'indep' or 'negcorr'.")

    # Preserve the order in which conditions occur in the input.
    trial_types = list(dict.fromkeys(feature.trial_type.values.tolist()))

    coords = {
        "trial_type": trial_types,
        "parcel": feature.parcel.values,
    }
    shape = (len(trial_types), feature.sizes["parcel"])

    tvals = xr.DataArray(
        np.full(shape, np.nan, dtype=float),
        dims=("trial_type", "parcel"),
        coords=coords,
        name="t",
    )
    pvals = xr.DataArray(
        np.full(shape, np.nan, dtype=float),
        dims=("trial_type", "parcel"),
        coords=coords,
        name="p",
    )
    sample_count = xr.DataArray(
        np.zeros(shape, dtype=int),
        dims=("trial_type", "parcel"),
        coords=coords,
        name="n",
    )

    for trial_type in trial_types:
        condition = feature.where(
            feature.trial_type == trial_type,
            drop=True,
        )

        for parcel in feature.parcel.values:
            values = condition.sel(parcel=parcel).values.astype(float)
            values = values[np.isfinite(values)]

            n_valid = values.size
            sample_count.loc[dict(trial_type=trial_type, parcel=parcel)] = n_valid

            if n_valid < 2:
                continue

            # Perform an intercept-only OLS one-sample test:
            # feature_i = beta_0 + error, H0: beta_0 == 0.
            design = np.ones((n_valid, 1), dtype=float)
            fit = sm.OLS(values, design).fit()

            tvals.loc[dict(trial_type=trial_type, parcel=parcel)] = fit.tvalues[0]
            pvals.loc[dict(trial_type=trial_type, parcel=parcel)] = fit.pvalues[0]

    pvals_fdr = xr.full_like(pvals, np.nan, dtype=float)
    rejected = xr.full_like(pvals, False, dtype=bool)
    pvals_fdr.name = "p_fdr"
    rejected.name = "rejected"

    # Treat each trial type as a separate family of parcel-wise tests.
    for trial_type in trial_types:
        values = pvals.sel(trial_type=trial_type).values
        valid = np.isfinite(values)

        if not np.any(valid):
            continue

        reject_valid, adjusted_valid = fdrcorrection(
            values[valid],
            alpha=alpha,
            method=fdr_method,
        )

        pvals_fdr.loc[dict(trial_type=trial_type)].values[valid] = adjusted_valid
        rejected.loc[dict(trial_type=trial_type)].values[valid] = reject_valid

    result = xr.Dataset(
        {
            "t": tvals,
            "p": pvals,
            "p_fdr": pvals_fdr,
            "rejected": rejected,
            "n": sample_count,
        }
    )
    result.attrs["alpha"] = alpha
    result.attrs["fdr_method"] = fdr_method

    result.to_netcdf(output_statistics)


def _parcel_statistics_to_vertex_map(
    statistics: xr.Dataset,
    image: xr.DataArray,
    nvertices: int,
    trial_type: str,
) -> np.ndarray:
    """Map significant parcel t-values onto reconstructed brain vertices.

    Vertices that were not reconstructed, belong to non-significant parcels,
    or have non-finite t-values remain NaN. Scalp vertices of the image are ignored.
    """
    if "t" not in statistics or "rejected" not in statistics:
        raise ValueError("Statistics must contain 't' and 'rejected' variables.")

    if "trial_type" not in statistics.coords:
        raise ValueError("Statistics must contain a 'trial_type' coordinate.")

    if trial_type not in statistics.trial_type.values:
        raise ValueError(f"Trial type {trial_type!r} is not present in statistics.")

    if "vertex" not in image.dims or "parcel" not in image.coords:
        raise ValueError(
            "Image must contain a 'vertex' dimension and parcel coordinate."
        )

    tvals = statistics["t"].sel(trial_type=trial_type)
    rejected = statistics["rejected"].sel(trial_type=trial_type)

    significant = {}
    for parcel in statistics.parcel.values:
        tval = float(tvals.sel(parcel=parcel))
        is_rejected = bool(rejected.sel(parcel=parcel))

        if is_rejected and np.isfinite(tval):
            significant[parcel] = tval

    # images that are not restricted to the brain also contain scalp vertices
    if "is_brain" in image.coords:
        image = image.sel(vertex=image.is_brain.values)

    vertex_map = np.full(nvertices, np.nan, dtype=float)

    for vertex, parcel in zip(
        image.vertex.values,
        image.parcel.values,
        strict=True,
    ):
        vertex = int(vertex)

        if vertex < 0 or vertex >= nvertices:
            raise ValueError(
                f"Vertex index {vertex} is outside the surface range "
                f"0..{nvertices - 1}."
            )

        if parcel in significant:
            vertex_map[vertex] = significant[parcel]

    return vertex_map


def image_visualization(
    input_statistics: str | Path,
    input_image: str | Path,
    output_figure: str | Path,
    head_model: str | Path = "colin27",
    trial_type: str = "motor",
) -> None:
    """Plot FDR-significant parcel t-values on the reconstruction surface.

    Parcel-level t-statistics are expanded onto the reconstructed vertices
    using the parcel coordinate stored in the image reconstruction. Vertices
    outside the reconstruction and vertices belonging to parcels that do not
    survive FDR correction are shown as NaN.

    Args:
        input_statistics: Parcel-level statistics NetCDF file.
        input_image: Image-reconstruction NetCDF file containing vertex IDs
            and parcel labels.
        output_figure: Output PNG filename.
        head_model: Head model specification used for reconstruction (see
            :func:`_load_head_model`).
        trial_type: Trial type to visualize.
    """
    output_figure = Path(output_figure)
    output_figure.parent.mkdir(parents=True, exist_ok=True)

    statistics = xr.load_dataset(input_statistics)
    image = xr.load_dataarray(input_image)
    head = _load_head_model(head_model)

    vertex_map = _parcel_statistics_to_vertex_map(
        statistics=statistics,
        image=image,
        nvertices=head.brain.nvertices,
        trial_type=trial_type,
    )

    finite = vertex_map[np.isfinite(vertex_map)]
    if finite.size:
        limit = float(np.max(np.abs(finite)))
        if limit == 0:
            limit = 1.0
    else:
        limit = 1.0

    plotter = pv.Plotter(
        shape=(2, 3),
        off_screen=True,
        window_size=(1200, 800),
    )

    vertices = np.asarray(
        head.brain.vertices.pint.dequantify().values,
        dtype=float,
    )
    centroid = vertices.mean(axis=0)
    extent = np.ptp(vertices, axis=0)
    distance = max(float(extent.max()) * 4.0, 1.0)

    views = {
        "left": ((0, 0), np.array([-1.0, 0.0, 0.0])),
        "superior": ((0, 1), np.array([0.0, 0.0, 1.0])),
        "right": ((0, 2), np.array([1.0, 0.0, 0.0])),
        "anterior": ((1, 0), np.array([0.0, 1.0, 0.0])),
        "posterior": ((1, 2), np.array([0.0, -1.0, 0.0])),
    }

    for view, (subplot, direction) in views.items():
        plotter.subplot(*subplot)

        plot_surface(
            plotter,
            head.brain,
            color=vertex_map,
            cmap="seismic",
            clim=(-limit, limit),
            nan_color=(0.9, 0.9, 0.9),
            show_scalar_bar=(view == "superior"),
            scalar_bar_args={"title": "t-value"},
            pickable=False,
        )

        view_up = (
            np.array([0.0, 1.0, 0.0])
            if view == "superior"
            else np.array([0.0, 0.0, 1.0])
        )
        plotter.camera_position = [
            centroid + direction * distance,
            centroid,
            view_up,
        ]
        plotter.add_text(view, position="lower_left", font_size=10)

    plotter.subplot(1, 1)
    alpha = statistics.attrs.get("alpha")
    title = f"{trial_type}: FDR-significant parcel t-values"
    if alpha is not None:
        title += f"\nalpha={alpha}"
    plotter.add_text(title, position="upper_left", font_size=12)

    plotter.screenshot(str(output_figure))
    plotter.close()


# Steps that assemble a head model folder from an MRIsegmentation run
# (start_segmentation_cedalion), called by workflows/headmodel.

# masks of the pipeline under the segmentation types of the shipped head models
MASK_FILES = {
    "csf": "mask_csf.nii",
    "gm": "mask_gray.nii",
    "scalp": "mask_skin.nii",
    "skull": "mask_bone.nii",
    "wm": "mask_white.nii",
}
AIR_MASK = "mask_air.nii"
SCALP_SURFACE = "mask_scalp.obj"
BRAIN_SURFACE = "mask_brain.obj"
INFLATED_SURFACE = "cortex_inflated.obj"
VERTEX_COORDINATES = "brain_vertex_coordinates.csv"
PARCEL_COLORS = "parcel_colors.json"
VOXEL_TO_VERTEX = "voxel_to_vertex_brain.mtx.gz"
LANDMARKS = "landmarks.mrk.json"

FIDUCIALS = ("Nz", "Iz", "LPA", "RPA")
# parcels without voxels and colors, matched as in TwoSurfaceHeadModel
MEDIAL_WALL_PATTERN = "Background|Medial_Wall"

_MNI_SOURCES = ("mni152", "mni305", "deformation")


def _optional(path) -> str | None:
    """A path from a Snakemake input that may be absent (empty list or None)."""
    if path is None or isinstance(path, str):
        return path or None
    path = list(path)
    if len(path) > 1:
        raise ValueError(f"expected at most one file, got {path}")
    return str(path[0]) if path else None


def _load_obj(path) -> trimesh.Trimesh:
    return trimesh.load(path, process=False, force="mesh")


def _surface_ras(obj_file, affine) -> trimesh.Trimesh:
    """A pipeline OBJ (1-based voxel indices) as a mesh in RAS mm."""
    mesh = _load_obj(obj_file)
    ras = nib.affines.apply_affine(affine, np.asarray(mesh.vertices) - 1.0)
    return trimesh.Trimesh(ras, mesh.faces, process=False)


def _is_medial_wall(names) -> np.ndarray:
    return pd.Series(names, dtype=str).str.contains(
        MEDIAL_WALL_PATTERN, case=False
    ).to_numpy()


def _sample_deformation(field: str | Path, positions_mm: np.ndarray) -> np.ndarray:
    """Values of an SPM deformation field at world positions (trilinear).

    An SPM deformation (``y_*.nii``, ``iy_*.nii``) stores at each voxel of its own
    grid the world position in another space, as a 5-D image (X, Y, Z, 1, 3).

    Args:
        field: The deformation NIfTI.
        positions_mm: World positions on the grid of the field, shape (N, 3).

    Returns:
        The mapped positions in mm, shape (N, 3).

    Raises:
        ValueError: If the field is not a deformation or a position lies outside
            its grid.
    """
    image = nib.load(field)
    if image.ndim != 5 or image.shape[3:] != (1, 3):
        raise ValueError(f"{field} is no SPM deformation field (X, Y, Z, 1, 3).")
    ijk = nib.affines.apply_affine(np.linalg.inv(image.affine), positions_mm)
    upper = np.array(image.shape[:3]) - 1
    outside = np.any((ijk < -0.5) | (ijk > upper + 0.5), axis=1)
    if outside.any():
        raise ValueError(
            f"{outside.sum()} positions lie outside the grid of {field}; is it the "
            "field of this image (iy_ maps native to MNI, y_ MNI to native)?"
        )
    data = np.asarray(image.dataobj, dtype=np.float32)[:, :, :, 0, :]
    return np.stack(
        [map_coordinates(data[..., c], ijk.T, order=1, mode="nearest")
         for c in range(3)],
        axis=1,
    )


def _vertex_mni152(
    vertices_ras: np.ndarray, mni_from: str, deformation: str | Path | None = None
) -> np.ndarray:
    """MNI152 coordinates of positions given in the RAS of the image.

    Args:
        vertices_ras: Positions in the RAS of the segmented image, mm, shape (N, 3).
        mni_from: How the image RAS relates to MNI152:
            ``"mni152"`` the image RAS is MNI152 (ICBM-152 templates);
            ``"mni305"`` the image RAS is MNI305 (Colin27), mapped with
            :data:`cedalion.dot.utils.mni305_to_mni152`;
            ``"deformation"`` the ``iy_`` deformation field of the segmentation is
            sampled at the positions. With the MRIsegmentation image it lands in
            the template space of SPM's tissue probability map, not in the RAS of
            a particular MNI152 template.
        deformation: The ``iy_`` field, required for ``"deformation"``.

    Returns:
        MNI152 coordinates in mm, shape (N, 3).

    Raises:
        ValueError: If ``mni_from`` is unknown, or ``"deformation"`` comes without
            the field.
    """
    if mni_from == "mni152":
        return np.asarray(vertices_ras, dtype=float)
    if mni_from == "mni305":
        matrix = mni305_to_mni152.pint.dequantify().values
        return nib.affines.apply_affine(matrix, vertices_ras)
    if mni_from == "deformation":
        if deformation is None:
            raise ValueError("mni_from 'deformation' needs the iy_ deformation field.")
        return _sample_deformation(deformation, vertices_ras)
    raise ValueError(f"mni_from must be one of {_MNI_SOURCES}, got {mni_from!r}.")


def _vertex_parcels(parcels_json: str | Path, nvertices: int) -> np.ndarray:
    """Parcel name of every vertex of the brain surface, from ``parcels.json``.

    Args:
        parcels_json: ``parcels.json`` of the run, 0-based vertex indices.
        nvertices: Number of vertices of the brain surface.

    Returns:
        Parcel names in vertex order.

    Raises:
        ValueError: Unless every vertex is in exactly one parcel.
    """
    parcels = read_parcellations(parcels_json)
    vertices = parcels["Vertices"].to_numpy()
    outside = (vertices < 0) | (vertices >= nvertices)
    counts = np.bincount(vertices[~outside], minlength=nvertices)
    if outside.any() or np.any(counts != 1):
        raise ValueError(
            f"{parcels_json}: {np.sum(counts == 0)} vertices are in no parcel, "
            f"{np.sum(counts > 1)} in more than one, and {outside.sum()} indices "
            f"lie outside 0..{nvertices - 1}."
        )
    return parcels["Label"].to_numpy().astype(str)


def _parcel_colors(parcels_json: str | Path) -> dict[str, list[int]]:
    """8-bit colors of the parcels in file order, without the medial wall.

    Names as :func:`~cedalion.io.anatomy.read_parcellations` returns them, colors
    as the file writes them.

    Args:
        parcels_json: ``parcels.json`` with a ``Color`` (RGB in 0..1) per parcel.

    Returns:
        Mapping of parcel name to ``[r, g, b]`` in 0..255, the format of the
        shipped ``parcel_colors.json``.
    """
    entries = json.loads(Path(parcels_json).read_text())
    labels = read_parcellations(parcels_json)["Label"]
    # explode repeats the row index of the file entry for every vertex
    labels = labels[~labels.index.duplicated()].sort_index()
    return {
        name: [int(round(255 * c)) for c in entries[row]["Color"]]
        for row, name, medial in zip(labels.index, labels, _is_medial_wall(labels))
        if not medial
    }


def _brain_voxel_to_vertex(
    brain_mask: np.ndarray,
    affine: np.ndarray,
    brain_ras: trimesh.Trimesh,
    vertex_parcels: np.ndarray,
) -> scipy.sparse.coo_array:
    """Parcel-aware mapping of brain voxels onto cortex vertices.

    Each voxel takes the parcel of its nearest vertex. Then
    :func:`~cedalion.geometry.meshing.parcel_aware_voxels_to_vertices_map` maps it
    onto the nearest vertex of that parcel after projection onto the surface, and
    voxel stealing gives every parcel vertex at least one voxel. Voxels of the
    medial wall stay unmapped.

    Args:
        brain_mask: Boolean volume (gm | wm).
        affine: Voxel-to-RAS transform of the mask.
        brain_ras: Cortex surface in RAS mm.
        vertex_parcels: Parcel name of every vertex.

    Returns:
        Sparse matrix (number of grid voxels, number of vertices) with a one for
        each mapped voxel, rows in C order of the grid as in
        :func:`cedalion.dot.utils.map_segmentation_mask_to_surface`.
    """
    flat_index = np.flatnonzero(brain_mask)
    voxel_ijk = np.column_stack(np.unravel_index(flat_index, brain_mask.shape))
    voxel_ras = nib.affines.apply_affine(affine, voxel_ijk)

    vertex_parcels = np.asarray(vertex_parcels).astype(str)
    skip_parcels = tuple(np.unique(vertex_parcels[_is_medial_wall(vertex_parcels)]))
    _, nearest = scipy.spatial.KDTree(brain_ras.vertices).query(voxel_ras, workers=-1)

    surface = cdc.TrimeshSurface(brain_ras, "ras", cedalion.units.mm)
    surface.vertex_coords["parcel"] = vertex_parcels
    cell_coords = xr.DataArray(
        voxel_ras,
        dims=("label", "ras"),
        coords={"label": np.arange(len(voxel_ras)),
                "parcel": ("label", vertex_parcels[nearest])},
    ).pint.quantify("mm")
    voxel_to_vertex, _ = parcel_aware_voxels_to_vertices_map(
        surface, cell_coords, skip_parcels=skip_parcels, voxel_stealing=True
    )
    voxel_to_vertex = np.asarray(voxel_to_vertex.values)
    mapped = voxel_to_vertex >= 0
    return scipy.sparse.coo_array(
        (np.ones(mapped.sum()), (flat_index[mapped], voxel_to_vertex[mapped])),
        shape=(brain_mask.size, len(brain_ras.vertices)),
    )


def _surface_topology(mesh: trimesh.Trimesh) -> dict:
    """Vertex and face counts, Euler number and watertightness of a surface.

    A closed surface without handles is a topological sphere with Euler number
    V - E + F = 2; each handle lowers it by 2.

    Args:
        mesh: The surface.

    Returns:
        Dictionary with ``vertices``, ``faces``, ``euler_number``, ``watertight``
        and ``components``.
    """
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "euler_number": int(mesh.euler_number),
        "watertight": bool(mesh.is_watertight),
        "components": int(len(mesh.split(only_watertight=False))),
    }


def make_landmarks(
    scalp_surface: str,
    reference: str,
    fiducials_mni152: str,
    mni152_to_native: str,
    fiducials_estimate: str,
    landmarks: str,
    fiducials_report: str,
    fiducials: str | None = None,
    max_snap_mm: float = 20.0,
):
    """Build the 10-10 landmarks on the scalp surface of an MRIsegmentation run.

    The ``y_`` deformation field of the segmentation maps the MNI152 fiducials
    into the image; this estimate is written unsnapped to ``fiducials_estimate``.
    The fiducials Nz, Iz, LPA and RPA come from the markup file ``fiducials``, or
    from the estimate without it. They are snapped onto the scalp, then
    :class:`LandmarksBuilder1010` builds the 10-10 system.

    Args:
        scalp_surface: ``mask_scalp.obj`` (1-based voxel indices of ``reference``).
        reference: NIfTI on the grid of the surface (e.g. ``mask_gray.nii``).
        fiducials_mni152: Markup file of the fiducials in MNI152.
        mni152_to_native: The ``y_`` deformation field of the segmentation.
        fiducials_estimate: Output markup file of the estimate in the RAS of the
            image.
        landmarks: Output markup file of the landmarks in the RAS of the image.
        fiducials_report: Output JSON with the source of the fiducials, and per
            fiducial the snap distance and the distance to its estimate.
        fiducials: Markup file of the fiducials in the RAS of the image; None
            builds the landmarks from the estimate.
        max_snap_mm: A fiducial farther from the scalp raises an error, which is
            what fiducials in another space look like.

    Raises:
        ValueError: If a fiducial is missing, or a fiducial is farther than
            ``max_snap_mm`` from the scalp.
    """
    fiducials = _optional(fiducials)

    affine = nib.load(reference).affine
    scalp = cdc.TrimeshSurface(
        _surface_ras(scalp_surface, affine), crs="ras", units=cedalion.units.mm
    )

    estimate = read_mrk_json(fiducials_mni152, crs="ras").pint.dequantify()
    native = _sample_deformation(mni152_to_native, estimate.values).astype(float)
    estimate = estimate.copy(data=native).pint.quantify()
    save_mrk_json(str(fiducials_estimate), estimate, "ras")
    if fiducials is None:
        points, source = estimate, "estimate"
    else:
        points, source = read_mrk_json(fiducials, crs="ras"), "file"

    labels = [str(label) for label in points.label.values]
    missing = [f for f in FIDUCIALS if f not in labels
               or f not in estimate.label.values]
    if missing:
        raise ValueError(f"the fiducials or their estimate lack {missing}.")

    snapped = scalp.snap(points)
    distance = np.linalg.norm(
        snapped.pint.dequantify().values - points.pint.dequantify().values, axis=1
    )
    used = points.sel(label=list(FIDUCIALS)).pint.dequantify().values
    estimated = estimate.sel(label=list(FIDUCIALS)).pint.dequantify().values
    report = {
        "source": source,
        "coordinate_system": "ras",
        "snap_distance_mm": {lb: float(d) for lb, d in zip(labels, distance)},
        "estimate_distance_mm": {
            lb: float(d)
            for lb, d in zip(FIDUCIALS, np.linalg.norm(used - estimated, axis=1))
        },
    }
    worst = int(np.argmax(distance))
    if distance[worst] > max_snap_mm:
        raise ValueError(
            f"fiducial {labels[worst]} is {distance[worst]:.1f} mm from the scalp "
            f"(max_snap_mm {max_snap_mm}); are the fiducials in the RAS of "
            f"{reference}?"
        )
    is_fiducial = np.isin(labels, FIDUCIALS)
    points = xr.concat((points[~is_fiducial], snapped[is_fiducial]), dim="label")

    built = LandmarksBuilder1010(scalp, points).build()
    save_mrk_json(str(landmarks), built, "ras")
    report["landmarks"] = int(built.sizes["label"])
    Path(fiducials_report).write_text(json.dumps(report, indent=1))


def make_head_model(
    masks: list[str],
    scalp_surface: str,
    brain_surface: str,
    parcels: str,
    landmarks: str,
    manifest: str,
    name: str,
    mni_from: str,
    ras_crs: str | None = None,
    mni_deformation: str | None = None,
    inflated_surface: str | None = None,
):
    """Write a head model folder from the outputs of an MRIsegmentation run.

    The folder of ``manifest`` receives the masks, both surfaces, the brain vertex
    table (parcel and MNI152 coordinates per vertex), the parcel colors, the
    voxel-to-vertex mapping, the optional inflated cortex, and the manifest. Parcel
    names and colors come from ``parcels.json``.

    Args:
        masks: The six tissue masks ``mask_{air,skin,bone,csf,gray,white}.nii``.
        scalp_surface: ``mask_scalp.obj``.
        brain_surface: ``mask_brain.obj``.
        parcels: ``parcels.json``.
        landmarks: Landmarks markup file, copied into the folder if elsewhere.
        manifest: Output ``headmodel_manifest.json``; its folder is the head model.
        name: Name of the head model.
        mni_from: ``mni152`` (the image RAS is MNI152), ``mni305`` (the image RAS
            is MNI305, mapped with :data:`cedalion.dot.utils.mni305_to_mni152`) or
            ``deformation`` (the ``iy_`` deformation field of the segmentation
            sampled at the vertices).
        ras_crs: Name of the RAS coordinate system in the manifest; None keeps the
            name cedalion derives from the NIfTI header.
        mni_deformation: The ``iy_`` deformation field of the segmentation,
            required for ``deformation``.
        inflated_surface: Inflated cortex OBJ in the vertex order of the brain
            surface, or None.

    Raises:
        ValueError: If a mask is missing, the masks are on different grids, a
            vertex is not in exactly one parcel, or the inflated surface does not
            match the brain surface.
    """
    folder = Path(manifest).parent
    folder.mkdir(parents=True, exist_ok=True)
    by_name = {Path(m).name: Path(m) for m in masks}
    missing = sorted(set([*MASK_FILES.values(), AIR_MASK]) - set(by_name))
    if missing:
        raise ValueError(f"masks lack {missing}.")
    reference = nib.load(by_name[MASK_FILES["gm"]])
    affine = reference.affine
    for fname in by_name.values():
        image = nib.load(fname)
        if image.shape != reference.shape or not np.allclose(image.affine, affine):
            raise ValueError(f"{fname} is not on the grid of {MASK_FILES['gm']}.")
        shutil.copyfile(fname, folder / fname.name)
    shutil.copyfile(scalp_surface, folder / SCALP_SURFACE)
    shutil.copyfile(brain_surface, folder / BRAIN_SURFACE)

    brain_ras = _surface_ras(brain_surface, affine)
    vertex_parcels = _vertex_parcels(parcels, len(brain_ras.vertices))

    mni = _vertex_mni152(brain_ras.vertices, mni_from, _optional(mni_deformation))
    pd.DataFrame({
        "vertex": np.arange(len(vertex_parcels)),
        "parcel": vertex_parcels,
        "mni152_r": mni[:, 0],
        "mni152_a": mni[:, 1],
        "mni152_s": mni[:, 2],
    }).to_csv(folder / VERTEX_COORDINATES, index=False, float_format="%.3f")
    (folder / PARCEL_COLORS).write_text(json.dumps(_parcel_colors(parcels), indent=1))

    brain_mask = (np.asarray(nib.load(by_name[MASK_FILES["gm"]]).dataobj) > 0) | (
        np.asarray(nib.load(by_name[MASK_FILES["wm"]]).dataobj) > 0
    )
    mapping = _brain_voxel_to_vertex(brain_mask, affine, brain_ras, vertex_parcels)
    with gzip.open(folder / VOXEL_TO_VERTEX, "wb") as fout:
        scipy.io.mmwrite(fout, mapping)

    if Path(landmarks).resolve() != (folder / LANDMARKS).resolve():
        shutil.copyfile(landmarks, folder / LANDMARKS)

    content = {
        "format_version": 1,
        "name": name,
        "mask_files": MASK_FILES,
        "brain_surface_obj": BRAIN_SURFACE,
        "scalp_surface_obj": SCALP_SURFACE,
        "surfaces_are_zero_based": False,
        "landmarks_ras_file": LANDMARKS,
        "brain_vertex_coordinates": VERTEX_COORDINATES,
        "voxel_to_vertex_mapping": VOXEL_TO_VERTEX,
        "parcel_colors": PARCEL_COLORS,
    }
    if ras_crs:
        content["ras_crs"] = ras_crs
    inflated_surface = _optional(inflated_surface)
    if inflated_surface is not None:
        inflated = _load_obj(inflated_surface)
        if len(inflated.vertices) != len(brain_ras.vertices) or not np.array_equal(
            inflated.faces, brain_ras.faces
        ):
            raise ValueError(
                f"{inflated_surface} does not have the vertices and faces of "
                f"{brain_surface}."
            )
        shutil.copyfile(inflated_surface, folder / INFLATED_SURFACE)
        content["inflated_surface_obj"] = INFLATED_SURFACE
    Path(manifest).write_text(json.dumps(content, indent=2))


def head_model_qc(
    manifest: str,
    fiducials_report: str,
    qc_report: str,
    max_estimate_distance_mm: float = 20.0,
):
    """Load a head model folder and report the checks of the workflow.

    The report lists grid and affine, voxels per tissue, topology of scalp and
    brain surface, parcels without a vertex, parcel vertices without a voxel, the
    source of the fiducials, their snap distance and distance to their estimate,
    and the landmark count. Warnings come for a scalp with handles (Euler number
    below 2): markers or other objects next to the head end up in the scalp and
    break the landmark construction. They come for fiducials that are only the
    estimate, and for a fiducial farther than ``max_estimate_distance_mm`` from
    its estimate, which is what swapped fiducials look like.

    Args:
        manifest: ``headmodel_manifest.json`` of the folder.
        fiducials_report: JSON written by :func:`make_landmarks`.
        qc_report: Output JSON.
        max_estimate_distance_mm: Distance of a fiducial to its estimate above
            which a warning comes.

    Raises:
        RuntimeError: If the head model cannot be loaded.
    """
    try:
        head = TwoSurfaceHeadModel.from_manifest(manifest)
    except Exception as exc:
        raise RuntimeError(f"{manifest}: the head model cannot be loaded.") from exc
    folder = Path(manifest).parent
    content = json.loads(Path(manifest).read_text())

    gm = nib.load(folder / content["mask_files"]["gm"])
    masks = head.segmentation_masks
    # a mask holds the index of its tissue type, not ones
    voxels = {str(t): int((masks.sel(segmentation_type=t) > 0).sum())
              for t in masks.segmentation_type.values}
    surfaces = {
        key: _surface_topology(_load_obj(folder / content[f"{key}_surface_obj"]))
        for key in ("scalp", "brain")
    }

    table = pd.read_csv(folder / content["brain_vertex_coordinates"])
    colors = json.loads((folder / content["parcel_colors"]).read_text())
    present = set(table.parcel)
    voxel_count = np.asarray(head.voxel_to_vertex_brain.sum(axis=0)).ravel()
    is_parcel = ~_is_medial_wall(table.parcel)

    fiducials = json.loads(Path(fiducials_report).read_text())
    report = {
        "manifest": str(manifest),
        "grid": list(gm.shape),
        "affine": np.asarray(gm.affine).round(6).tolist(),
        "ras_crs": head.t_ijk2ras.dims[0],
        "voxels_per_tissue": voxels,
        "surfaces": surfaces,
        "parcels": int(np.sum(~_is_medial_wall(sorted(present)))),
        "parcels_without_vertex": sorted(set(colors) - present),
        "parcel_vertices": int(is_parcel.sum()),
        "parcel_vertices_without_voxel": int(np.sum(voxel_count[is_parcel] == 0)),
        "fiducial_snap_distance_mm": fiducials["snap_distance_mm"],
        "fiducial_source": fiducials["source"],
        "fiducial_estimate_distance_mm": fiducials["estimate_distance_mm"],
        "landmarks": (
            0 if head.landmarks is None else int(head.landmarks.sizes["label"])
        ),
        "warnings": [],
    }
    euler = surfaces["scalp"]["euler_number"]
    if euler < 2:
        message = (
            f"{manifest}: the scalp surface has {(2 - euler) // 2} handle(s) "
            f"(Euler number {euler}); check the image for markers, see `erase`."
        )
        report["warnings"].append(message)
    if fiducials["source"] == "estimate":
        report["warnings"].append(
            f"{manifest}: the fiducials are the estimate from the MNI152 fiducials; "
            "pick them on the scalp and give the file as fiducials in the sample sheet."
        )
    far = {lb: d for lb, d in fiducials["estimate_distance_mm"].items()
           if d > max_estimate_distance_mm}
    if far:
        report["warnings"].append(
            f"{manifest}: fiducials farther than {max_estimate_distance_mm} mm from "
            "their estimate: "
            + ", ".join(f"{lb} {d:.1f} mm" for lb, d in far.items())
            + "; check the fiducials file for swapped or misplaced points."
        )
    for message in report["warnings"]:
        warnings.warn(message)
    Path(qc_report).write_text(json.dumps(report, indent=1))
