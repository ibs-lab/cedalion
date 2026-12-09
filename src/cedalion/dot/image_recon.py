"""Solver for the image reconstruction problem."""

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import pandas as pd
import pint
import scipy.stats
import xarray as xr
from scipy.sparse import csr_array
from scipy.spatial import KDTree
from tqdm import tqdm

import cedalion.dot.forward_model as fwm
import cedalion.io.utils as ioutils
import cedalion.typing as cdt
import cedalion.utils
import cedalion.xrutils as xrutils
from cedalion import cite, nirs, units
from cedalion.dot.head_model import TwoSurfaceHeadModel

logger = logging.getLogger("cedalion")

ReconMode = Literal["conc", "mua", "mua2conc"]
SpatialNormalization = Literal["global", "per_compartment"]

# predefined parameter sets

# we could define constants of parameters that work well together, e.g. based on
# Laura's parameter scans:
REG_TIKHONOV_ONLY = dict(
    alpha_meas=0.001,
    alpha_spatial=None,
    apply_c_meas=False,
)

REG_PAPER_MUA_SBF = dict(
    alpha_meas=1e4,
    alpha_spatial=1e-2,
    apply_c_meas=True,
    lambda_R_conc=1e-6
)
"""Optimal set of regularization parameters according to an optimization study for a
ball squeezing dataset. :cite:t:`Carlton2026`.
"""

SBF_GAUSSIANS_DENSE = dict(
    mask_threshold=-2,
    threshold_brain=1 * units.mm,
    threshold_scalp=5 * units.mm,
    sigma_brain=1 * units.mm,
    sigma_scalp=5 * units.mm,
)
"""Optimal set of Gaussian SBF parameters according to an optimization study for a
ball squeezing dataset. :cite:t:`Carlton2026`.
"""

SBF_GAUSSIANS_SPARSE = dict(
    mask_threshold=-2,
    threshold_brain=5 * units.mm,
    threshold_scalp=20 * units.mm,
    sigma_brain=5 * units.mm,
    sigma_scalp=20 * units.mm,
)
"""A sparse set of gaussians SBFs."""


def estimate_alpha_meas(C_meas, K=0.01):
    """Implements a heuristic for choosing alpha_meas.

    The strength of the regularization is determined by the relative scale of the C and
    R regularization matrices, which is encoded in the ratio:

        K = median(eig( lambda_meas C )) / max(eig( lambda_R A R A'))

    In past analyses K was about 0.01 .. 0.1. With this a heuristic for choosing
    alpha_meas can be formed:

        alpha_meas = K / median(eig(C_meas))

    Args:
        C_meas: diagonal values of C_meas matrix
        K : relative scale of C and R regularization matrices
    """

    return K / np.median(C_meas)


def _as_list(arrays: xr.DataArray | list[xr.DataArray]) -> list[xr.DataArray]:
    """Wrap a single DataArray into a list."""
    if isinstance(arrays, xr.DataArray):
        return [arrays]
    return list(arrays)


def _measurement_rows(sensitivities: list[xr.DataArray]) -> pd.MultiIndex:
    """The (wavelength, channel) pairs measured by a list of sensitivities."""
    return pd.MultiIndex.from_tuples(
        [
            (wavelength, channel)
            for S in sensitivities
            for wavelength in S.wavelength.values
            for channel in S.channel.values
        ],
        names=["wavelength", "channel"],
    )


def _check_sensitivities(sensitivities: list[xr.DataArray], dim: str):
    """Check that a list of sensitivities can be combined into one inverse problem.

    In probes in which not all channels share the same wavelengths, each group of
    channels with identical wavelengths has its own sensitivity. These must describe
    the same unknowns and each (wavelength, channel) pair may occur only once.

    Args:
        sensitivities: Each with dims (channel, dim, wavelength).
        dim: The dimension of the unknowns, i.e. 'vertex' or 'kernel'.
    """

    first = sensitivities[0]

    for other in sensitivities[1:]:
        same_unknowns = other.sizes[dim] == first.sizes[dim] and all(
            (name in other.coords)
            and np.array_equal(other.coords[name].values, coord.values)
            for name, coord in first.coords.items()
            if coord.dims == (dim,)
        )
        if not same_unknowns:
            raise ValueError(f"All sensitivities must have the same '{dim}' coords.")

    if not _measurement_rows(sensitivities).is_unique:
        raise ValueError(
            "Each (wavelength, channel) pair may occur in only one sensitivity."
        )


def _concat_flat_channels(arrays: list[xr.DataArray]) -> xr.DataArray:
    """Concatenate arrays along their flat_channel dimension."""
    if len(arrays) == 1:
        return arrays[0]

    return xr.concat(
        arrays, dim="flat_channel", join="exact", coords="minimal", compat="override"
    )


def _stack_measurements(arrays: list[xr.DataArray]) -> xr.DataArray:
    """Stack the wavelength and channel dims of one or more arrays into flat_channel.

    Args:
        arrays: Arrays with wavelength and channel dims, e.g. time series of channel
            groups with different wavelengths. All other dims must match.

    Returns:
        The combined array with a (wavelength, channel) multi-index on its
        flat_channel dim. dims: (..., flat_channel)
    """

    stacked = _concat_flat_channels([fwm.stack_flat_channel(a) for a in arrays])

    if not stacked.indexes["flat_channel"].is_unique:
        raise ValueError(
            "Each (wavelength, channel) pair may occur in only one time series."
        )

    return stacked


def _select_rows(
    stacked: xr.DataArray, rows: pd.MultiIndex, name: str
) -> xr.DataArray:
    """Select (wavelength, channel) pairs of a stacked array in the order of rows.

    Args:
        stacked: An array as returned by _stack_measurements. dims: (..., flat_channel)
        rows: The (wavelength, channel) pairs to select.
        name: The name of the array in error messages.

    Returns:
        The selected pairs, without flat_channel index. dims: (..., flat_channel)
    """

    indices = stacked.indexes["flat_channel"].get_indexer(rows)

    if np.any(indices < 0):
        raise ValueError(f"{name} misses channel(s) of the sensitivity matrix!")

    return stacked.reset_index("flat_channel").isel(flat_channel=indices)


class SpatialBasisFunctions(ABC):
    """Base for SBF implementations."""

    @property
    @abstractmethod
    def H(self) -> xr.DataArray | list[xr.DataArray]:
        """The sensitivity in kernel space.

        A list, if the spatial basis functions were built from a list of
        sensitivities.
        """
        pass

    @abstractmethod
    def kernel_to_image_space_conc(self, conc_img: xr.DataArray) -> xr.DataArray:
        """Transform an image from kernel to image space in recon. mode 'conc'."""
        pass

    @abstractmethod
    def kernel_to_image_space_mua(self, mua_img: xr.DataArray) -> xr.DataArray:
        """Transform an image from kernel to image space in recon. mode 'mua'."""

    def kernel_covariance_to_image_variance(
        self, cov: np.ndarray, brain_only: bool = False
    ) -> np.ndarray:
        """Transform a covariance matrix of kernel weights into per-vertex variances.

        For an image x = G.T @ w with kernel weights w of covariance ``cov``, the
        variance of each vertex is diag(G.T @ cov @ G).

        Args:
            cov: covariance matrix of the kernel weights, shape (kernel, kernel).
            brain_only: if True, cov refers to the brain kernels only and variances
                are returned for the brain vertices only.

        Returns:
            Variances per vertex, shape (vertex,).
        """
        raise NotImplementedError()

    @abstractmethod
    def to_file(self, fname : Path | str):
        """Serialize prepared spatial basis functions into a file.

        Args:
            fname: path of the output file.
        """
        pass

    @classmethod
    @abstractmethod
    def from_file(cls, fname : Path | str) -> "SpatialBasisFunctions":
        """Load prepared spatial basis functions from a file.

        Args:
            fname: path of the file to read from.

        Returns:
            SpatialBasisFunctions: Loaded spatial basis functions instance.
        """
        pass


class OriginalGaussianSpatialBasisFunctions:
    def __init__(
        self,
        head_model: TwoSurfaceHeadModel,
        Adot: xr.DataArray,
        threshold_brain: cdt.QLength,
        threshold_scalp: cdt.QLength,
        sigma_brain: cdt.QLength,
        sigma_scalp: cdt.QLength,
        mask_threshold: float,
    ):
        """Gaussian Spatial Basis Functions for DOT image reconstruction.

        Represents the unknown absorption image as a weighted sum of Gaussian
        kernels placed on the head surface, reducing the ill-posed inverse problem
        to a lower-dimensional one. Optimal parameter sets for this implementation
        are given in :cite:t:`Carlton2026`.

        Args:
            head_model: TwoSurfaceHeadModel providing brain and scalp surfaces.
            Adot: Sensitivity matrix (channel × vertex × wavelength).
            threshold_brain: Maximum distance from a sensitivity vertex for a brain
                kernel centre to be included (log-scale units).
            threshold_scalp: Maximum distance from a sensitivity vertex for a scalp
                kernel centre to be included (log-scale units).
            sigma_brain: Spatial width of brain Gaussian kernels.
            sigma_scalp: Spatial width of scalp Gaussian kernels.
            mask_threshold: Log-sensitivity threshold; vertices below this value are
                excluded from the kernel support.
        """

        cite("Carlton2026")
        cedalion.utils.deprecated_api(
            "This implementation of gaussian basis functions will be replaced."
        )

        self.threshold_brain = threshold_brain
        self.threshold_scalp = threshold_scalp
        self.sigma_brain = sigma_brain
        self.sigma_scalp = sigma_scalp
        self.mask_threshold = mask_threshold

        self._mask : xr.DataArray = None # shape (vertex)
        self.G_brain : xr.DataArray = None # shape (vertex, kernel)
        self.G_scalp : xr.DataArray = None  # shape (vertex, kernel)
        self.H: xr.DataArray = None  # shape(channel, kernel, wavelength)

        # compute _G
        self._compute_sensitivity_mask(Adot)
        self._compute_G_gaussian_kernels(head_model)
        self._compute_H(Adot)


    def _compute_sensitivity_mask(self, Adot, wavelength_idx: int = 0):
        """Compute sensitivity mask based on intensity threshold.

        The mask selects those vertices whose summed contribution to the sensitivity
        of all channels is above 10^(mask_threshold).

        Args:
            Adot: Sensitivity matrix.
            wavelength_idx: Index of wavelength to use for mask computation.
        """

        intensity = np.log10(
            Adot.isel(wavelength=wavelength_idx)
            .sum("channel")
            .clip(min=10 ** (self.mask_threshold - 1))  # avoid log10(0)
        )

        mask = intensity > self.mask_threshold
        mask = mask.drop_vars("wavelength")  # keep the is_brain coordinate
        self._mask = mask

    def _downsample_mesh(
        self, mesh: xr.DataArray, threshold: cdt.QLength, mask: np.ndarray
    ) -> xr.DataArray:
        """Downsample the mesh to get seeds of spatial bases.

        Args:
            mesh: vertices of either the brain or scalp surface.
            threshold: distance between vertices in downsampled mesh.
            mask: boolean mask to select mesh vertices

        Returns:
            downsampled mesh vertices as a xr.DataArray

        Initial Contributors:
            - Yuanyuan Gao
            - Laura Carlton | lcarlton@bu.edu | 2024

        """
        # Downsample the mesh using the specified method
        mesh_units = mesh.pint.units
        threshold = threshold.to(mesh_units).magnitude

        mesh = mesh.rename({"label": "vertex"}).pint.dequantify()
        mesh_masked = mesh[mask, :]
        mesh_new = []

        for vv in tqdm(mesh_masked):
            if len(mesh_new) == 0:
                mesh_new.append(vv)
                tree = KDTree(mesh_new)  # Build KDTree for the first point
                continue

            # Query the nearest neighbor within the threshold
            distance, _ = tree.query(vv, distance_upper_bound=threshold)

            # If no point is within the threshold, append the new point
            if distance == float("inf"):
                mesh_new.append(vv)
                tree = KDTree(mesh_new)  # Rebuild the KDTree with the new point

        mesh_new_xr = xr.DataArray(
            mesh_new,
            dims=mesh.dims,
            coords={"vertex": np.arange(len(mesh_new))},
            attrs={"units": mesh_units},
        )

        mesh_new_xr = mesh_new_xr.pint.quantify()

        return mesh_new_xr


    def _get_gaussian_kernels_on_mesh(
        self, mesh_downsampled: xr.DataArray, mesh: xr.DataArray, sigma: cdt.QLength
    ):
        """Compute the matrix containing the spatial bases.

        Args:
            mesh_downsampled: vertices of either the downsampled brain or scalp surface.
                This is used to define the centers of the spatial bases.
            mesh: the original fully sampeld mesh vertices of the brain or scalp.
            sigma: standard deviation used for defining the Gaussian kernel.

        Returns:
            xr.DataArray: matrix containing the spatial bases

        Initial Contributors:
            - Yuanyuan Gao
            - Laura Carlton | lcarlton@bu.edu | 2024

        """
        # Create Gaussian kernels based on the mesh and parameters
        assert mesh.pint.units == mesh_downsampled.pint.units

        mesh_units = mesh.pint.units
        sigma = sigma.to(mesh_units).magnitude

        # Covariance matrix
        cov_matrix = (sigma**2) * np.eye(3)
        inv_cov = np.linalg.inv(cov_matrix)  # Inverse of Cov_matrix
        det_cov = np.linalg.det(cov_matrix)  # Determinant of Cov_matrix
        denominator = np.sqrt((2 * np.pi) ** 3 * det_cov)  # Pre-calculate denominator

        mesh_downsampled = mesh_downsampled.pint.dequantify().values
        mesh = mesh.pint.dequantify().values

        diffs = mesh_downsampled[:, None, :] - mesh[None, :, :]

        # Efficient matrix multiplication using np.einsum to compute
        # (x-mu)' * inv_cov * (x-mu) for all pairs
        exponents = -0.5 * np.einsum("ijk,kl,ijl->ij", diffs, inv_cov, diffs)

        # Compute the kernel matrix
        kernel_matrix = np.exp(exponents) / denominator
        n_vertex = mesh.shape[0]

        dimensions = kernel_matrix.shape

        if dimensions[0] != n_vertex:
            dims = ["kernel", "vertex"]
            #n_kernel = dimensions[0]
        else:
            dims = ["vertex", "kernel"]
            #n_kernel = dimensions[1]

        kernel_matrix_xr = xr.DataArray(
            kernel_matrix,
            dims=dims,
            #coords={"vertex": np.arange(n_vertex), "kernel": np.arange(n_kernel)},
        )

        kernel_matrix_xr = kernel_matrix_xr.transpose("vertex", "kernel")
        return kernel_matrix_xr


    def _compute_G_gaussian_kernels(self, head_model : TwoSurfaceHeadModel):
        """Compute the G matrix which contains all the information of the spatial basis.

        Args:
            head_model: Head model with brain and scalp surfaces.

        Initial Contributors:
            - Yuanyuan Gao
            - Laura Carlton | lcarlton@bu.edu | 2024
        """
        brain_downsampled = self._downsample_mesh(
            head_model.brain.vertices,
            self.threshold_brain,
            self._mask.sel(vertex=self._mask.is_brain),
        )
        scalp_downsampled = self._downsample_mesh(
            head_model.scalp.vertices,
            self.threshold_scalp,
            self._mask.sel(vertex=~self._mask.is_brain),
        )

        self.G_brain = self._get_gaussian_kernels_on_mesh(
            brain_downsampled, head_model.brain.vertices, self.sigma_brain
        )
        self.G_scalp = self._get_gaussian_kernels_on_mesh(
            scalp_downsampled, head_model.scalp.vertices, self.sigma_scalp
        )

        vertices = np.arange(head_model.brain.nvertices + head_model.scalp.nvertices)
        kernel = np.arange(self.G_brain.sizes["kernel"] + self.G_scalp.sizes["kernel"])

        self.G_brain = self.G_brain.assign_coords(
            {
                "vertex": vertices[: head_model.brain.nvertices],
                "kernel": kernel[: self.G_brain.sizes["kernel"]],
            }
        )

        self.G_scalp = self.G_scalp.assign_coords(
            {
                "vertex": vertices[head_model.brain.nvertices:],
                "kernel": kernel[self.G_brain.sizes["kernel"]:],
            }
        )


    def _compute_H(self, Adot : xr.DataArray):
        """Compute the H matrix for spatial basis functions.

        Transforms the sensitivity matrix into the spatial basis space.

        Args:
            Adot: Sensitivity matrix shape=(channel, vertex, wavelength)
        """
        assert Adot.dims == ("channel", "vertex", "wavelength")

        n_channel = len(Adot.channel)
        n_wavelength = len(Adot.wavelength)

        # number of kernels
        n_k_brain = self.G_brain.sizes["kernel"]
        n_k = self.G_brain.sizes["kernel"] + self.G_scalp.sizes["kernel"]

        H = np.zeros((n_channel, n_k, n_wavelength))
        for w in range(n_wavelength):
            Adot_w = Adot.isel(wavelength=w).values
            H[:, :n_k_brain, w] = Adot_w[:, Adot.is_brain] @ self.G_brain.values
            H[:, n_k_brain:, w] = Adot_w[:, ~Adot.is_brain] @ self.G_scalp.values

        is_brain = np.ones(n_k, dtype=np.bool_)
        is_brain[n_k_brain:] = False

        H = xr.DataArray(H, dims=("channel", "kernel", "wavelength"))

        H = H.assign_coords(
            {
                "channel": Adot.channel,
                "wavelength": Adot.wavelength,
                "kernel": np.concatenate(
                    [self.G_brain.kernel.values, self.G_scalp.kernel.values]
                ),
                "is_brain": ("kernel", is_brain),
            }
        )
        self.H = H


    def kernel_to_image_space_mua(self, X : np.ndarray) -> np.ndarray:
        """Convert kernel space reconstructions to image space for mua.

        Args:
            X: Reconstruction values in kernel space. shape (kernel, ...)

        Returns:
            np.ndarray: Reconstruction values in image space.
        """

        nkernels_brain = self.G_brain.sizes["kernel"]
        has_scalp = X.sizes["kernel"] > nkernels_brain

        sb_X_brain = X[{"kernel":slice(0,nkernels_brain)}]

        X_brain = xrutils.contract(self.G_brain, sb_X_brain, dim="kernel")

        if has_scalp:
            sb_X_scalp = X[{"kernel": slice(nkernels_brain, None)}]
            X_scalp = xrutils.contract(self.G_scalp, sb_X_scalp, dim="kernel")

        if has_scalp:
            is_brain = np.zeros(
                X_brain.sizes["vertex"] + X_scalp.sizes["vertex"], dtype=bool
            )
            is_brain[:X_brain.sizes["vertex"]] = True
            X = xr.concat([X_brain, X_scalp], dim="vertex").assign_coords(
                {"is_brain": ("vertex", is_brain)}
            )
        else:
            is_brain = np.ones(X_brain.sizes["vertex"], dtype=bool)
            X = X_brain.assign_coords({"is_brain": ("vertex", is_brain)})

        return X



    def kernel_to_image_space_conc(self, X) -> np.ndarray:
        """Convert kernel space reconstructions to image space for concentration.

        Args:
            X: Reconstruction values in kernel space.

        Returns:
            np.ndarray: Reconstruction values in image space with HbO/HbR split.
        """

        assert "flat_kernel" in X.dims


        X = xrutils.unstack(X, "flat_kernel", ("chromo", "kernel"))

        # FIXME limited to two chromophores
        #split = X.shape[0]//2
        nkernels_brain = self.G_brain.sizes["kernel"]
        has_scalp = X.sizes["kernel"] > nkernels_brain

        sb_X_brain_hbo = X[{"kernel":slice(0,nkernels_brain)}].loc[{"chromo" : "HbO"}]
        sb_X_brain_hbr = X[{"kernel":slice(0,nkernels_brain)}].loc[{"chromo" : "HbR"}]

        X_hbo_brain = xrutils.contract(self.G_brain, sb_X_brain_hbo, dim="kernel")
        X_hbr_brain = xrutils.contract(self.G_brain, sb_X_brain_hbr, dim="kernel")

        X_brain = xr.concat(
            [X_hbo_brain, X_hbr_brain], dim="chromo", coords={"chromo": ["HbO", "HbR"]}
        )

        if has_scalp:
            sb_X_scalp_hbo = X[{"kernel": slice(nkernels_brain, None)}].loc[
                {"chromo": "HbO"}
            ]
            sb_X_scalp_hbr = X[{"kernel": slice(nkernels_brain, None)}].loc[
                {"chromo": "HbR"}
            ]

            X_hbo_scalp = xrutils.contract(self.G_scalp, sb_X_scalp_hbo, dim="kernel")
            X_hbr_scalp = xrutils.contract(self.G_scalp, sb_X_scalp_hbr, dim="kernel")

            X_scalp = xr.concat([X_hbo_scalp, X_hbr_scalp], dim="chromo")
            X_scalp = X_scalp.assign_coords({"chromo": ["HbO", "HbR"]})
        if has_scalp:
            is_brain = np.zeros(
                X_brain.sizes["vertex"] + X_scalp.sizes["vertex"], dtype=bool
            )
            is_brain[:X_brain.sizes["vertex"]] = True
            X = xr.concat([X_brain, X_scalp], dim="vertex").assign_coords(
                {"is_brain": ("vertex", is_brain)}
            )
        else:
            is_brain = np.ones(X_brain.sizes["vertex"], dtype=bool)
            X = X_brain.assign_coords({"is_brain": ("vertex", is_brain)})

        X = X.transpose("chromo", "vertex", ...)
        return X


    def to_file(self, fname : Path | str):
        """Serialize prepared Gaussian spatial basis functions to HDF5 file.

        Args:
            fname: path of the output file.
        """

        with h5py.File(fname, "w") as fout:
            ioutils.xarray_to_hdfgroup(fout, self.H, "H")
            ioutils.xarray_to_hdfgroup(fout, self.G_brain, "G_brain")
            ioutils.xarray_to_hdfgroup(fout, self.G_scalp, "G_scalp")
            ioutils.xarray_to_hdfgroup(fout, self._mask, "_mask")

            for name in [
                "threshold_brain",
                "threshold_scalp",
                "sigma_brain",
                "sigma_scalp",
                "mask_threshold",
            ]:
                fout["/"].attrs[name] = str(getattr(self, name))



    @classmethod
    def from_file(cls, fname : Path | str) -> "OriginalGaussianSpatialBasisFunctions":
        """Load prepared Gaussian spatial basis functions from HDF5 group.

        Args:
            fname: path of the file to read from.

        Returns:
            GaussianSpatialBasisFunctions: Loaded instance.
        """

        sbf = cls.__new__(cls)
        with h5py.File(fname, "r") as f:
            sbf.H = ioutils.xarray_from_hdfgroup(f, "H")
            sbf.G_brain = ioutils.xarray_from_hdfgroup(f, "G_brain")
            sbf.G_scalp = ioutils.xarray_from_hdfgroup(f, "G_scalp")
            sbf._mask = ioutils.xarray_from_hdfgroup(f, "_mask")

            for name in [
                "threshold_brain",
                "threshold_scalp",
                "sigma_brain",
                "sigma_scalp",
            ]:
                setattr(sbf, name, pint.Quantity(f["/"].attrs[name]))

            setattr(sbf, "mask_threshold", float(f["/"].attrs["mask_threshold"]))

        return sbf

class GaussianSpatialBasisFunctions(SpatialBasisFunctions):
    """Gaussian Spatial Basis Functions.

    Args:
        head_model: a TwoSurfaceHeadModel with brain and scalp surfaces
        Adot : the sensitivity matrix or, for probes in which not all channels share
            the same wavelengths, a list of sensitivity matrices (see ImageRecon).
        threshold_brain: the distance between kernel centers on the brain
        threshold_scalp: the distance between kernel centers on scalp
        sigma_brain: the width of the gaussians on the brain
        sigma_scalp : the width of the gaussians on the scalp
        mask_threshold: log10(sensitivity) threshold for vertices to be considered
        verbose: controls visibility of status messages and progress bar
    """

    def __init__(
        self,
        head_model: TwoSurfaceHeadModel,
        Adot: xr.DataArray | list[xr.DataArray],
        threshold_brain: cdt.QLength,
        threshold_scalp: cdt.QLength,
        sigma_brain: cdt.QLength,
        sigma_scalp: cdt.QLength,
        mask_threshold: float,
        verbose: bool = True,
    ):
        self.threshold_brain = threshold_brain
        self.threshold_scalp = threshold_scalp
        self.sigma_brain = sigma_brain
        self.sigma_scalp = sigma_scalp
        self.mask_threshold = mask_threshold
        self.verbose = verbose

        self._mask: xr.DataArray = None  # shape (vertex)

        # H integrates Adot, i.e. it describes each kernel's influence on each channel
        # shape(channel, kernel, wavelength). A list if Adot is a list.
        self._H: xr.DataArray | list[xr.DataArray] = None

        # G contains the kernel's value for each vertex
        self._G: csr_array = None  # shape (kernel, vertex)

        # coordinate arrays of G. Have to keep them separate since G is not a DataArray
        self._G_kernel : np.ndarray = None
        self._G_kernel_is_brain: np.ndarray = None
        self._G_vertex_is_brain: np.ndarray = None
        self._G_vertex_parcel: np.ndarray = None

        self.nkernel_brain : int = None
        self.nvertices_brain : int = None

        # compute _G
        self._compute_sensitivity_mask(Adot)
        self._compute_G_gaussian_kernels(head_model)
        self._compute_H(Adot)

        cite("Carlton2026")

    @property
    def H(self):
        return self._H


    def _compute_sensitivity_mask(self, Adot, wavelength_idx: int = 0):
        """Compute sensitivity mask based on intensity threshold.

        The mask selects those vertices whose summed contribution to the sensitivity
        of all channels is above 10^(mask_threshold).

        Args:
            Adot: Sensitivity matrix or list of sensitivity matrices.
            wavelength_idx: Index of wavelength to use for mask computation. For a
                list of sensitivities it indexes the wavelengths of each sensitivity.
        """

        Adots = _as_list(Adot)
        _check_sensitivities(Adots, "vertex")

        # sum over all channels of all sensitivities
        intensity = sum(
            A.isel(wavelength=wavelength_idx).sum("channel") # FIXME maybe min over wl?
            for A in Adots
        )

        intensity = np.log10(
            intensity.clip(min=10 ** (self.mask_threshold - 1))  # avoid log10(0)
        )

        mask = intensity > self.mask_threshold
        # but keep the is_brain coordinate
        mask = mask.drop_vars("wavelength", errors="ignore")
        self._mask = mask


    def _downsample_mesh(
        self, mesh: xr.DataArray, threshold: cdt.QLength, mask: np.ndarray
    ) -> xr.DataArray:
        """Downsample the mesh to get seeds of spatial bases.

        Args:
            mesh: vertices of either the brain or scalp surface.
            threshold: distance between vertices in downsampled mesh.
            mask: boolean mask to select mesh vertices

        Returns:
            downsampled mesh vertices as a xr.DataArray

        Initial Contributors:
            - Yuanyuan Gao
            - Laura Carlton | lcarlton@bu.edu | 2024

        """
        # Downsample the mesh using the specified method
        mesh_units = mesh.pint.units
        threshold = threshold.to(mesh_units).magnitude

        mesh = mesh.rename({"label": "vertex"}).pint.dequantify()
        mesh_masked = mesh[np.asarray(mask, dtype=bool), :].values
        nmasked = mesh_masked.shape[0]

        sel_indices = [0]

        for vertex_index in tqdm(np.arange(1, nmasked), disable=not self.verbose):
            vv = mesh_masked[vertex_index, :]

            dists = np.linalg.norm(mesh_masked[sel_indices, :] - vv[None, :], axis=1)
            if not np.any(dists <= threshold):
                sel_indices.append(vertex_index)

        mesh_new = mesh_masked[sel_indices]

        mesh_new_xr = xr.DataArray(
            mesh_new,
            dims=mesh.dims,
            coords={"vertex": np.arange(len(mesh_new))},
            attrs={"units": mesh_units},
        )

        mesh_new_xr = mesh_new_xr.pint.quantify()

        return mesh_new_xr


    def _get_gaussian_kernels_on_mesh(
        self,
        mesh_downsampled: xr.DataArray,
        mesh: xr.DataArray,
        sigma: cdt.QLength,
        vertex_indices: np.ndarray,
        G_shape : tuple[int,int]
    ):
        """Compute the matrix containing the spatial bases.

        Args:
            mesh_downsampled: vertices of either the downsampled brain or scalp surface.
                This is used to define the centers of the spatial bases.
            mesh: the original fully sampeld mesh vertices of the brain or scalp.
            sigma: standard deviation used for defining the Gaussian kernel.
            vertex_indices: The column indices in the resulting sparse G matrix.
            G_shape: the shape of the resulting G matrix

        Returns:
            xr.DataArray: matrix containing the spatial bases

        Initial Contributors:
            - Yuanyuan Gao
            - Laura Carlton | lcarlton@bu.edu | 2024

        """
        # Create Gaussian kernels based on the mesh and parameters
        assert mesh.pint.units == mesh_downsampled.pint.units

        mesh_units = mesh.pint.units
        sigma = sigma.to(mesh_units).magnitude

        mesh_downsampled = mesh_downsampled.pint.dequantify().values
        mesh = mesh.pint.dequantify().values

        n_kernel = len(mesh_downsampled)
        #n_vertex = len(mesh)

        norm_pdf = scipy.stats.norm(scale=sigma).pdf

        # csr data structures
        csr_data = []
        csr_indices = []
        csr_indptr = [0]
        csr_ndata = 0

        for i_kernel in tqdm(np.arange(n_kernel), disable=not self.verbose):
            dists = np.linalg.norm(mesh_downsampled[[i_kernel],:] - mesh, axis=1)
            kernel_values = norm_pdf(dists)

            # change kernel normalization to match original implementation
            kernel_values /= (2 * np.pi * sigma**2)

            indices : np.ndarray = np.flatnonzero(kernel_values >= 1e-16)
            csr_indices.append( vertex_indices[indices] )
            csr_data.append(kernel_values[indices])
            csr_ndata += len(indices)
            csr_indptr.append(csr_ndata)

        csr_indices = np.hstack(csr_indices)
        csr_data = np.hstack(csr_data)

        kernel_matrix = csr_array(
            (csr_data, csr_indices, csr_indptr), shape=(n_kernel, G_shape[1])
        )

        return kernel_matrix


    def _compute_G_gaussian_kernels(self, head_model : TwoSurfaceHeadModel):
        """Compute the G matrix which contains all the information of the spatial basis.

        Args:
            head_model: Head model with brain and scalp surfaces.

        Initial Contributors:
            - Yuanyuan Gao
            - Laura Carlton | lcarlton@bu.edu | 2024
        """

        # downsample brain and scalp meshes. These vertices will become the centers
        # of the spatial basis funct
        brain_downsampled = self._downsample_mesh(
            head_model.brain.vertices,
            self.threshold_brain,
            self._mask.sel(vertex=self._mask.is_brain),
        )
        scalp_downsampled = self._downsample_mesh(
            head_model.scalp.vertices,
            self.threshold_scalp,
            self._mask.sel(vertex=~self._mask.is_brain),
        )

        # unique vertex indices of the brain and scalp surfaces
        vidx_brain = np.arange(head_model.brain.nvertices)
        vidx_scalp = np.arange(
            head_model.brain.nvertices,
            head_model.brain.nvertices + head_model.scalp.nvertices,
        )
        n_kernel = len(brain_downsampled) + len(scalp_downsampled)
        n_vertex = head_model.brain.nvertices + head_model.scalp.nvertices

        self.nkernel_brain = len(brain_downsampled)
        self.nvertices_brain = head_model.brain.nvertices

        G_shape = (n_kernel, n_vertex)

        G_brain = self._get_gaussian_kernels_on_mesh(
            brain_downsampled,
            head_model.brain.vertices,
            self.sigma_brain,
            vidx_brain,
            G_shape,
        )

        G_scalp = self._get_gaussian_kernels_on_mesh(
            scalp_downsampled,
            head_model.scalp.vertices,
            self.sigma_scalp,
            vidx_scalp,
            G_shape,
        )

        self._G = scipy.sparse.vstack((G_brain, G_scalp))

        self._G_kernel = np.arange(n_kernel)
        self._G_kernel_is_brain = np.zeros(n_kernel, dtype=bool)
        self._G_kernel_is_brain[:self.nkernel_brain] = True
        self._G_vertex_is_brain = np.zeros(n_vertex, dtype=bool)
        self._G_vertex_is_brain[:self.nvertices_brain] = True

        brain_vertex_coords = getattr(head_model.brain, "vertex_coords", {})
        if "parcel" in brain_vertex_coords:
            self._G_vertex_parcel = np.hstack(
                (
                    brain_vertex_coords["parcel"],
                    [None] * head_model.scalp.nvertices,
                )
            )


    def _compute_H(self, Adot : xr.DataArray | list[xr.DataArray]):
        """Compute the H matrix for spatial basis functions.

        Transforms the sensitivity matrix into the spatial basis space.

        Args:
            Adot: Sensitivity matrix shape=(channel, vertex, wavelength) or a list
                of these.
        """
        if isinstance(Adot, xr.DataArray):
            self._H = self._to_kernel_space(Adot)
        else:
            self._H = [self._to_kernel_space(A) for A in Adot]


    def _to_kernel_space(self, Adot : xr.DataArray) -> xr.DataArray:
        """Transform a sensitivity matrix into the spatial basis space.

        Args:
            Adot: Sensitivity matrix shape=(channel, vertex, wavelength)

        Returns:
            The sensitivity in kernel space. shape=(channel, kernel, wavelength)
        """
        assert Adot.dims == ("channel", "vertex", "wavelength")

        H = xrutils.dot_dataarray_csr(Adot, self._G, ["kernel", "vertex"])

        H = H.assign_coords(
            {
                "kernel": self._G_kernel,
                "is_brain": ("kernel", self._G_kernel_is_brain),
            }
        )

        return H


    def kernel_to_image_space_mua(self, X : np.ndarray) -> np.ndarray:
        """Convert kernel space reconstructions to image space for mua.

        Args:
            X: Reconstruction values in kernel space. shape (kernel, ...)

        Returns:
            np.ndarray: Reconstruction values in image space.
        """

        n_kernels = len(self._G_kernel)
        n_kernels_brain = self._G_kernel_is_brain.sum()

        coords = {}

        if X.sizes["kernel"] == n_kernels:
            img = xrutils.dot_dataarray_csr(X, self._G, ["kernel", "vertex"])

            coords["is_brain"] = ("vertex", self._G_vertex_is_brain)
            if self._G_vertex_parcel is not None:
                coords["parcel"] = ("vertex", self._G_vertex_parcel)
        elif X.sizes["kernel"] == n_kernels_brain:  # brain_only == True
            img = xrutils.dot_dataarray_csr(
                X, self._G[:n_kernels_brain, :], ["kernel", "vertex"]
            )
            # FIXME even if only kernels on the brain are provided in X, G contains
            # vertices of the scalp which we have to select away afterwards.
            # It would be more efficient if these vertices would be cut from G.
            img = img.sel(vertex=self._G_vertex_is_brain)

            coords["is_brain"] = ("vertex", np.ones(img.sizes["vertex"], dtype=bool))
            if self._G_vertex_parcel is not None:
                coords["parcel"] = (
                    "vertex",
                    self._G_vertex_parcel[self._G_vertex_is_brain],
                )

        img = img.assign_coords(coords)

        return img


    def kernel_to_image_space_conc(self, X) -> np.ndarray:
        """Convert kernel space reconstructions to image space for concentration.

        Args:
            X: Reconstruction values in kernel space.

        Returns:
            np.ndarray: Reconstruction values in image space with HbO/HbR split.
        """

        assert "flat_kernel" in X.dims


        X = xrutils.unstack(X, "flat_kernel", ("chromo", "kernel"))

        n_kernels = len(self._G_kernel)
        n_kernels_brain = self._G_kernel_is_brain.sum()

        coords = {}

        if X.sizes["kernel"] == n_kernels:
            img = xrutils.dot_dataarray_csr(X, self._G, ["kernel", "vertex"])
            coords["is_brain"] = ("vertex", self._G_vertex_is_brain)
            if self._G_vertex_parcel is not None:
                coords["parcel"] = ("vertex", self._G_vertex_parcel)
        elif X.sizes["kernel"] == n_kernels_brain:  # brain_only == True
            img = xrutils.dot_dataarray_csr(
                X, self._G[:n_kernels_brain, :], ["kernel", "vertex"]
            )
            # FIXME even if only kernels on the brain are provided in X, G contains
            # vertices of the scalp which we have to select away afterwards.
            # It would be more efficient if these vertices would be cut from G.
            img = img.sel(vertex=self._G_vertex_is_brain)

            coords["is_brain"] = ("vertex", np.ones(img.sizes["vertex"], dtype=bool))
            if self._G_vertex_parcel is not None:
                coords["parcel"] = (
                    "vertex",
                    self._G_vertex_parcel[self._G_vertex_is_brain],
                )

        img = img.assign_coords(coords)

        return img


    def kernel_covariance_to_image_variance(
        self, cov: np.ndarray, brain_only: bool = False
    ) -> np.ndarray:
        """Transform a covariance matrix of kernel weights into per-vertex variances.

        Computes diag(G.T @ cov @ G) in chunks of vertices.

        Args:
            cov: covariance matrix of the kernel weights, shape (kernel, kernel).
            brain_only: if True, cov refers to the brain kernels only and variances
                are returned for the brain vertices only.

        Returns:
            Variances per vertex, shape (vertex,).
        """
        cov = np.asarray(cov)

        if brain_only:
            G = self._G[: self.nkernel_brain, :]
        else:
            G = self._G

        if cov.shape != (G.shape[0], G.shape[0]):
            raise ValueError(
                f"cov must have shape {(G.shape[0], G.shape[0])}, got {cov.shape}."
            )

        n_vertex = G.shape[1]
        variance = np.empty(n_vertex)

        chunk_size = 4096
        for v0 in range(0, n_vertex, chunk_size):
            v1 = min(v0 + chunk_size, n_vertex)
            G_chunk = G[:, v0:v1]  # sparse (kernel, chunk)
            cov_G = (G_chunk.T @ cov.T).T  # dense (kernel, chunk)
            variance[v0:v1] = np.asarray(G_chunk.multiply(cov_G).sum(axis=0)).ravel()

        if brain_only:
            variance = variance[self._G_vertex_is_brain]

        return variance


    def to_file(self, fname : Path | str):
        """Serialize prepared Gaussian spatial basis functions to HDF5 file.

        Args:
            fname: path of the output file.
        """
        raise NotImplementedError()


    @classmethod
    def from_file(cls, fname : Path | str) -> "GaussianSpatialBasisFunctions":
        """Load prepared Gaussian spatial basis functions from HDF5 group.

        Args:
            fname: path of the file to read from.

        Returns:
            GaussianSpatialBasisFunctions: Loaded instance.
        """

        raise NotImplementedError()


@dataclass
class _LinearProblem:
    """A linear inverse problem y = A u, solved independently of other problems.

    The unknowns u are vertices or kernels, with or without a chromophore dimension,
    depending on the options of ImageRecon. Recon mode 'conc' solves a single problem,
    the other modes solve one problem per wavelength.

    Attributes:
        A: The sensitivity. dims: (flat_channel, unknowns), where the unknowns dim is
            one of vertex, kernel, flat_vertex (chromo x vertex) or flat_kernel
            (chromo x kernel). The coordinates wavelength and channel label each row.
        R: Diagonal elements of the spatial prior. shape: (unknowns,)
        F: The matrix A @ R @ A.T shape: (flat_channel, flat_channel)
        wavelength: The wavelength of a per-wavelength problem.
    """

    A: xr.DataArray
    R: np.ndarray
    F: np.ndarray
    wavelength: float | None = None

    @property
    def rows(self) -> pd.MultiIndex:
        """The (wavelength, channel) labels of the rows of A."""
        return pd.MultiIndex.from_arrays(
            [self.A.wavelength.values, self.A.channel.values]
        )


class ImageRecon:
    """Implements image reconstruction methods for diffuse optical tomography.

    Args:
        Adot: the sensitivity matrix. In probes in which not all channels share the
            same wavelengths, read_snirf splits the time series into groups of
            channels with identical wavelengths (e.g. 'amp_690_830' and
            'amp_760_850'). For these, pass a list with one sensitivity matrix per
            group. All of them must have the same vertices. Spatial basis functions
            must then be built from the same list.
        recon_mode: select reconstruction method

            - 'conc': directly reconstruct hemoglobin concentrations from OD
                measurements at different wavelengths
            - 'mua': reconstruct absorption changes from OD measurements for each
                wavelength separately.
            - 'mua2conc': reconstruct absorption changes for each wavelength separately.
                Afterwards transform these to hemoglobin concentration changes.
                Requires that all channels share the same wavelengths.

        brain_only: if set to true, scalp vertices in Adot are ignored and the
            reconstruction is constrained to brain vertices

        alpha_meas: regularization parameter to adjust the balance between image
            noise and spatial resolution.

        alpha_spatial: regularization parameter that controls the effective depth of the
            reconstruction by controlling how strongly the vertex sensitivities are
            rescaled. A smaller alpha_spatial will more strongly suppress activation
            that is reconstructed on the scalp.

        spatial_normalization: selects the compartment over which the maximum
            sensitivity that scales alpha_spatial is taken.

            - 'global': one maximum over all vertices (scalp and brain together).
            - 'per_compartment': brain and scalp vertices are normalized separately,
                each by the maximum sensitivity of its own compartment.

            Ignored when alpha_spatial is None, and inconsequential when
            brain_only is True, since then only one compartment is present.

        lambda_R_conc: regularization parameter that sets the expected magnitude of the
            image covariance.

        apply_c_meas: controls whether the provided measurement covariance should be
            used for measurement regularization.

        spatial_basis_functions: if given reconstruct in the kernel space defined by the
            provided spatial-basis-function implementation. The result is returned in
            image space.
    """
    def __init__(
        self,
        Adot: xr.DataArray | list[xr.DataArray],
        *,
        alpha_meas: float = 0.001,
        alpha_spatial: float | None = None,
        spatial_normalization: SpatialNormalization = "global",
        lambda_R_conc: float | None = None,
        apply_c_meas: bool = False,
        recon_mode: ReconMode = "mua",
        brain_only: bool = False,
        spatial_basis_functions: SpatialBasisFunctions | None = None,
    ):
        cite("Carlton2026")
        cite("Markow2025")

        if recon_mode not in ["conc", "mua", "mua2conc"]:
            raise ValueError(
                "recon_mode must be set to either 'conc', 'mua' or 'mua2conc'!"
            )
        if spatial_normalization not in ["global", "per_compartment"]:
            raise ValueError(
                "spatial_normalization must be set to either 'per_compartment' or "
                "'global'!"
            )
        # error handling of invalid params

        self.recon_mode = recon_mode

        # regularization parameters
        self.alpha_meas = alpha_meas
        self.alpha_spatial = alpha_spatial
        self.spatial_normalization = spatial_normalization
        self.apply_c_meas = apply_c_meas
        self.lambda_R_conc = lambda_R_conc

        self.sbf = spatial_basis_functions
        self.Adot = Adot # dims: (channel, vertex, wavelength) FIXME can we remove this?
        self.brain_only = brain_only

        Adots = _as_list(Adot)
        _check_sensitivities(Adots, "vertex")

        # the wavelengths of all channels
        if len(Adots) == 1:
            self._wavelengths = list(Adots[0].wavelength.values)
        else:
            self._wavelengths = sorted(
                set(np.concatenate([A.wavelength.values for A in Adots]))
            )

        if recon_mode == "mua2conc" and any(
            A.sizes["wavelength"] != len(self._wavelengths) for A in Adots
        ):
            raise ValueError(
                "recon_mode 'mua2conc' requires that all channels share the same "
                "wavelengths. Use 'conc' instead."
            )

        # cache intermediate matrices to avoid recomputations

        # These would invalidate when Adot or reg./sbf. params. change. Changing
        # these requires a new instance of ImageRecon, so they are considered constants
        # here.
        self._problems: list[_LinearProblem] = self._build_problems()

        # The matrix to transform from absorption changes to concentrations
        self._mua2conc : xr.DataArray = None # dims: (wavelength, chromo)

        if self.recon_mode == "mua2conc":
            E = nirs.get_extinction_coefficients("prahl", self._wavelengths)
            self._mua2conc = xrutils.pinv(E)

        # W invalidates when C_meas or the measured channels change.
        # The problems restricted to the measured channels, e.g. after pruning,
        self._W_problems: list[_LinearProblem] = None
        # their pseudo_inverses (W=R@A.T@inv(F + lambda_meas C)), each
        # with dims (unknowns, flat_channel)
        self._W: list[xr.DataArray] = None
        # identifies C_meas and the measured channels. recompute W on change
        self._W_key: tuple = None


    def reconstruct(
        self,
        y: cdt.NDTimeSeries | list[cdt.NDTimeSeries],
        c_meas: xr.DataArray | list[xr.DataArray] | None = None,
    ) -> cdt.NDTimeSeries:
        """Reconstruct images from measurement data.

        Measurements are matched to the sensitivity by their wavelength and channel
        labels. y may contain fewer channels than the sensitivity, e.g. after pruning,
        but no channels that the sensitivity lacks. The pseudo-inverse is then
        calculated from the sensitivity of the measured channels only, so pruned
        channels do not contribute to the reconstruction.

        Args:
            y: optical density time series or time point data. In probes in which not
                all channels share the same wavelengths, a list of time series, e.g.
                one per group of channels. The order of the list does not matter.
            c_meas: Diagonal elements of the measurement covariance matrix (optional).
                dims: wavelength x channel. May be a list like y.

        Returns:
            Reconstructed images.
        """

        # y is optical density and dimensionless. Dequantify.
        # dims: (..., flat_channel)
        y = _stack_measurements([ts.pint.dequantify() for ts in _as_list(y)])

        self._update_W(y.indexes["flat_channel"], c_meas)

        img = self._to_image(self._apply_W(y))

        if self.recon_mode == "conc":
            return img.pint.quantify("M").pint.to("uM")

        mua_img = img.pint.quantify("1/mm")

        if self.recon_mode == "mua":
            return mua_img

        conc_img = xrutils.contract(self._mua2conc, mua_img, dim=["wavelength"])
        return conc_img.pint.to("uM")


    def get_image_noise(self, c_meas: xr.DataArray | list[xr.DataArray]):
        """Compute image noise/variance estimates.

        Propagates the measurement variances through the pseudo-inverse:
        diag(W @ diag(c_meas) @ W.T). If apply_c_meas is set, the time-averaged
        c_meas is also used for the measurement regularization of W.

        Args:
            c_meas: Diagonal elements of the measurement covariance matrix.
                dims: wavelength x channel and optionally time. A list of these if
                Adot is a list. Channels may be a subset of the sensitivity's
                channels, e.g. after pruning.

        Returns:
            xr.DataArray: Image noise estimates, time resolved if c_meas is.
        """

        if c_meas is None:
            raise ValueError("c_meas cannot be None for noise computation")

        # dims: (..., flat_channel)
        c_meas_stacked = _stack_measurements(
            [c.pint.dequantify() for c in _as_list(c_meas)]
        )

        self._update_W(c_meas_stacked.indexes["flat_channel"], c_meas)

        # Compute noise variance: diag(W @ C_meas @ W.T). With spatial basis
        # functions, the pseudo-inverse in vertex space is G.T @ W. (Mapping the
        # variances of the kernel weights with G would ignore the covariance of
        # overlapping kernels.)
        noise_var = []  # each with dims: (..., chromo, vertex) or (vertex, ...)
        for problem, W in zip(self._W_problems, self._W):
            c = _select_rows(c_meas_stacked, problem.rows, "c_meas")
            W_vertex = self._to_vertices(W)  # dims: (unknowns -> vertex, flat_channel)
            noise_var.append(xrutils.contract(W_vertex**2, c, "flat_channel"))

        return self._variance_to_conc(self._combine_problems(noise_var))


    # --- PREPARATION METHODS ---

    def _update_and_hash_cmeas(self, c_meas):
        if self.apply_c_meas:
            if c_meas is None:
                raise ValueError("c_meas must be provided when apply_c_meas is set.")
            else:
                c_meas = [c.pint.dequantify() for c in _as_list(c_meas)]
        else:
            # override any provided c_meas if apply_c_meas == False
            c_meas = None

        if c_meas is not None:
            # average over time if c_meas should still have a time dimension
            averaged = []
            for c in c_meas:
                time_dim = self._get_time_dimension(c)
                averaged.append(c if time_dim is None else c.mean(time_dim))

            c_meas = _stack_measurements(averaged)  # dims: (flat_channel,)

            # calculate a hash value for c_meas
            new_W_input_hash = hashlib.blake2b(
                c_meas.pint.dequantify().values.tobytes()
            ).hexdigest()
        else:
            new_W_input_hash = "no_c_meas"

        return c_meas, new_W_input_hash


    def _update_W(self, rows: pd.MultiIndex, c_meas):
        """(Re-)calculate W when rows or c_meas are new.

        Args:
            rows: The measured (wavelength, channel) pairs. Rows of the sensitivity
                that are not measured, e.g. pruned channels, are removed from the
                problems before W is calculated.
            c_meas: Measurement variances or None. Only used if apply_c_meas is set.
        """

        all_rows = self._problems[0].rows.append([p.rows for p in self._problems[1:]])
        unknown = ~rows.isin(all_rows)
        if np.any(unknown):
            raise ValueError(
                "This data contains channels which are not in the sensitivity matrix: "
                + ", ".join(f"{ch} ({wl} nm)" for wl, ch in rows[unknown][:5])
            )

        c_meas, c_meas_hash = self._update_and_hash_cmeas(c_meas)

        measured = [p.rows.isin(rows) for p in self._problems]
        key = (c_meas_hash, np.concatenate(measured).tobytes())

        if key != self._W_key:
            self._W_key = key
            self._W_problems = [
                self._restrict_problem(p, m) for p, m in zip(self._problems, measured)
            ]
            self._W = [self._calculate_W(p, c_meas) for p in self._W_problems]


    def _restrict_problem(
        self, problem: _LinearProblem, measured: np.ndarray
    ) -> _LinearProblem:
        """Remove the rows of a problem that are not measured.

        Args:
            problem: The problem with all rows of the sensitivity.
            measured: Boolean mask of the rows that are measured.

        Returns:
            The problem with the measured rows only.
        """

        if measured.all():
            return problem

        if not measured.any():
            if problem.wavelength is None:
                raise ValueError("This data contains no channels of the sensitivity.")
            raise ValueError(
                f"This data contains no channels at wavelength {problem.wavelength}."
            )

        return self._make_problem(
            problem.A.isel(flat_channel=measured), problem.wavelength
        )


    def _build_problems(self) -> list[_LinearProblem]:
        """Set up the linear problems for the selected recon_mode, sbf and brain_only.

        Returns:
            The problems to solve. One in recon mode 'conc' and one per wavelength
            otherwise.
        """

        # each with dims: (channel, kernel, wavelength) or (channel, vertex, wavelength)
        if self.sbf is not None:
            dim = "kernel"
            sensitivities = _as_list(self.sbf.H)
            _check_sensitivities(sensitivities, dim)

            if set(_measurement_rows(sensitivities)) != set(
                _measurement_rows(_as_list(self.Adot))
            ):
                raise ValueError(
                    "The spatial basis functions were built from different "
                    "sensitivities."
                )
        else:
            dim = "vertex"
            sensitivities = _as_list(self.Adot)

        if self.brain_only:
            sensitivities = [S.sel({dim: S.is_brain.values}) for S in sensitivities]

        if self.recon_mode == "conc":
            # dims: (flat_channel, flat_kernel) or (flat_channel, flat_vertex)
            A = _concat_flat_channels(
                [fwm.ForwardModel.compute_stacked_sensitivity(S) for S in sensitivities]
            )
            return [self._make_problem(A)]

        # dims: (flat_channel, kernel) or (flat_channel, vertex)
        A_flat = _concat_flat_channels(
            [
                fwm.stack_flat_channel(S)
                .reset_index("flat_channel")
                .transpose("flat_channel", ...)
                for S in sensitivities
            ]
        )

        return [
            self._make_problem(
                A_flat.isel(flat_channel=A_flat.wavelength.values == wavelength),
                wavelength,
            )
            for wavelength in self._wavelengths
        ]


    def _make_problem(
        self, A: xr.DataArray, wavelength: float | None = None
    ) -> _LinearProblem:
        """Precompute everything of a problem that does not depend on c_meas.

        Args:
            A: The sensitivity. dims: (flat_channel, unknowns)
            wavelength: The wavelength of a per-wavelength problem.

        Returns:
            The prepared problem.
        """

        # shape: (unknowns,)
        if self.alpha_spatial is None:
            R = np.ones(A.shape[1])
        else:
            R = self._calculate_prior_R(A).values.astype(float)

        F = (A.values * R) @ A.values.T  # shape: (flat_channel, flat_channel)

        return _LinearProblem(A, R, F, wavelength)


    # --- MATRIX COMPUTATION METHODS ---
    def _calculate_prior_R(self, A: xr.DataArray):
        """Compute spatial regularization prior (column scaling matrix).

        Calculates diagonal regularization matrix based on forward model sensitivity:
        R_j = 1 / (sum_i A_ij^2 + λ_spatial) where λ_spatial is scaled by max
        sensitivity. Vertices with high sensitivity get less regularization; low
        sensitivity vertices are smoothed more heavily.

        Parameters:
        A : numpy.ndarray or xr.DataArray
            Forward model matrix with shape (n_channels, n_vertices) or similar.
        alpha_spatial : float
            Spatial regularization weight controlling smoothness strength.

        Returns:
        R : numpy.ndarray or xr.DataArray
            Diagonal regularization matrix (as 1D array of diagonal elements)
            with same shape as columns of A.
        """

        B = np.sum((A**2), axis=0)  # summed over channels. dims: (unknowns,)

        if self.alpha_spatial is None:
            lambda_spatial = 1.
        elif self.spatial_normalization == "global":
            b = B.max()
            lambda_spatial = self.alpha_spatial * b
        else:
            # Normalize per compartment. Brain and scalp sensitivities differ by ~6
            # orders of magnitude, so a single global max is set by the scalp and makes
            # lambda_spatial constant across all brain vertices, disabling depth
            # weighting there. NeuroDOT's global max is a brain max only because its A
            # carries no scalp compartment.
            is_brain = A.is_brain.values.astype(bool)
            Bv = B.values
            if is_brain.all() or not is_brain.any():
                b = Bv.max()
            else:
                b = np.where(is_brain, Bv[is_brain].max(), Bv[~is_brain].max())

            lambda_spatial = self.alpha_spatial * b

        L = np.sqrt(B + lambda_spatial)
        Linv = 1 / L
        R = Linv**2

        return R


    def _calculate_W(self, problem: _LinearProblem, c_meas=None):
        """Calculate the pseudoinverse W of a problem.

        Args:
            problem: The problem to solve.
            c_meas: Measurement covariance matrix (optional).

        Returns:
            xr.DataArray: pseudoinverse W. dims: (unknowns, flat_channel)
        """

        A, F = problem.A, problem.F

        lambda_meas = self.alpha_meas * np.max(np.linalg.eigvalsh(F))

        # shape: (flat_channel, flat_channel)
        if c_meas is not None:
            C = np.diag(_select_rows(c_meas, problem.rows, "c_meas").values)
        else:
            C = np.eye(A.shape[0])

        D = problem.R[:, np.newaxis] * A.values.T  # shape: (unknowns, flat_channel)

        W = xr.DataArray(D @ np.linalg.inv(F + lambda_meas * C), dims=A.dims[::-1])

        return W.assign_coords(xrutils.coords_from_other(A, dims=W.dims))


    # --- IMAGE RECONSTRUCTION METHODS ---
    def _apply_W(self, y: xr.DataArray) -> list[xr.DataArray]:
        """Multiply each problem's W with its measurements.

        Measurements are matched to W by their (wavelength, channel) labels.

        Args:
            y: Optical density measurement data as returned by _stack_measurements.
                It must contain the rows of all problems in self._W_problems.
                dims: (..., flat_channel)

        Returns:
            The unknowns of each problem.
        """

        unknowns = []  # each with dims: (unknowns, ...)
        for problem, W in zip(self._W_problems, self._W):
            unknowns.append(
                xrutils.contract(W, _select_rows(y, problem.rows, "y"), "flat_channel")
            )

        return unknowns


    def _to_image(self, unknowns: list[xr.DataArray]) -> xr.DataArray:
        """Transform the unknowns of each problem into a single image.

        Args:
            unknowns: The values of the unknowns of each problem.
                dims: (unknowns, ...)

        Returns:
            The image in vertex space. dims: (..., chromo, vertex) in recon mode 'conc'
            and (wavelength, vertex, ...) otherwise.
        """

        return self._combine_problems([self._to_vertices(u) for u in unknowns])


    def _to_vertices(self, unknowns: xr.DataArray) -> xr.DataArray:
        """Map values of a problem's unknowns linearly to vertices.

        Args:
            unknowns: dims: (unknowns, ...)

        Returns:
            dims: (..., chromo, vertex) in recon mode 'conc' and (vertex, ...)
            otherwise.
        """

        if self.recon_mode == "conc":
            if self.sbf is not None:
                return self.sbf.kernel_to_image_space_conc(unknowns)

            return fwm.unstack_flat_vertex(unknowns)

        if self.sbf is not None:
            return self.sbf.kernel_to_image_space_mua(unknowns)

        return unknowns


    def _combine_problems(self, images: list[xr.DataArray]) -> xr.DataArray:
        """Combine the vertex space images of all problems into one image.

        Args:
            images: One image per problem as returned by _to_vertices.

        Returns:
            dims: (..., chromo, vertex) in recon mode 'conc' and
            (wavelength, vertex, ...) otherwise.
        """

        if self.recon_mode == "conc":
            (img,) = images
            return img

        img = xr.concat(images, dim="wavelength", coords="minimal", compat="override")
        return img.assign_coords(wavelength=[p.wavelength for p in self._problems])


    def _covariance_to_vertices(
        self, cov: np.ndarray, W: xr.DataArray
    ) -> xr.DataArray:
        """Map the covariance matrix of a problem's unknowns to vertex variances.

        With spatial basis functions the variance of the image x = G.T @ u is
        diag(G.T @ cov @ G). It depends on the covariances of overlapping kernels,
        so it can't be calculated from the variances of the unknowns alone.

        Args:
            cov: The covariance of the unknowns. shape: (unknowns, unknowns)
            W: The pseudo-inverse of the problem, which provides the coords of the
                unknowns. dims: (unknowns, flat_channel)

        Returns:
            The variances. dims: (chromo, vertex) in recon mode 'conc' and (vertex,)
            otherwise.
        """

        dim = W.dims[0]
        # dims: (unknowns,)
        variance = xr.DataArray(
            np.diag(cov), dims=dim, coords=xrutils.coords_from_other(W, dims=[dim])
        )
        variance = self._to_vertices(variance)

        if self.sbf is None:
            return variance

        if self.recon_mode == "conc":
            # transform the covariance of each chromophore's kernel weights separately
            values = []
            for chromo in variance.chromo.values:
                mask = W.chromo.values == chromo
                values.append(
                    self.sbf.kernel_covariance_to_image_variance(
                        cov[np.ix_(mask, mask)], self.brain_only
                    )
                )
            return variance.transpose("chromo", "vertex").copy(data=np.stack(values))

        return variance.copy(
            data=self.sbf.kernel_covariance_to_image_variance(cov, self.brain_only)
        )


    def _variance_to_conc(self, img: xr.DataArray) -> xr.DataArray:
        """Transform a variance image to concentrations in recon mode 'mua2conc'."""

        if self.recon_mode != "mua2conc":
            return img

        return xrutils.contract(self._mua2conc**2, img / units.mm**2, "wavelength")


    def get_image_noise_posterior(
        self, c_meas : xr.DataArray | list[xr.DataArray] | None = None
    ):
        """Compute posterior variance of reconstructed images.

        Calculates the diagonal of the posterior covariance matrix:
        Cov(X|y) = R - R * A^T @ (F + λ*C)^(-1) @ A * R
        where R is the spatial prior. Returns only the diagonal (variance at each
        vertex). With spatial basis functions the posterior covariance of the
        kernel weights is transformed to image space: diag(G^T Cov(X|y) G).

        The prior R is scaled by ``lambda_R_conc``, the expected magnitude of the image
        variance. Other than the reconstructed images, the posterior variance is
        proportional to it, so ``lambda_R_conc`` must be set.

        Parameters:
            c_meas : Measurement covariance matrix. A list of these if Adot is a list.

        Returns:
            xr.DataArray: Posterior variance of reconstructed images.

        Raises:
            ValueError: If ``lambda_R_conc`` is not set.
        """

        if self.lambda_R_conc is None:
            raise ValueError(
                "The posterior image variance scales with the prior variance "
                "lambda_R_conc, which is not set. Set lambda_R_conc or use "
                "get_image_noise."
            )

        if c_meas is None:
            rows = self._problems[0].rows.append([p.rows for p in self._problems[1:]])
        else:
            rows = _stack_measurements(_as_list(c_meas)).indexes["flat_channel"]

        self._update_W(rows, c_meas)

        if self.recon_mode == "conc":
            lambda_R = [self.lambda_R_conc]
        else:
            lambda_R_indirect = self.compute_lambda_R_indirect()
            lambda_R = [
                lambda_R_indirect.sel(wavelength=p.wavelength).values
                for p in self._W_problems
            ]

        mse_lst = []  # each with dims: (chromo, vertex) or (vertex,)
        for problem, W, lambda_R_problem in zip(self._W_problems, self._W, lambda_R):
            # the prior that W was calculated with. shape: (unknowns,)
            R = lambda_R_problem * problem.R

            if self.sbf is None:
                # Posterior variance (diagonal only)
                # mse_post(j) = R_j * (1 - (W A)_{jj})
                s = (W * problem.A.T).sum("flat_channel")  # multiply row i with col. i
                mse_lst.append(self._to_vertices(R * (1.0 - s)))
            else:
                # the full posterior covariance of the kernel weights
                # shape: (unknowns, unknowns)
                cov = np.diag(R) - (W.values @ problem.A.values) * R[np.newaxis, :]
                mse_lst.append(self._covariance_to_vertices(cov, W))

        mse_post = self._combine_problems(mse_lst)

        if self.recon_mode == "conc":
            # FIXME should probably not assume units here
            return mse_post.pint.quantify("molar**2")

        return self._variance_to_conc(mse_post)

    # --- HELPER METHODS FOR IMAGE COMPUTATION ---

    def _get_time_dimension(self, data: xr.DataArray) -> str | None:
        """Detect time dimension in data."""
        for dim in ['time', 'reltime']:
            if dim in data.dims:
                return dim
        return None

    def compute_lambda_R_indirect(self):
        """Compute wavelength-specific prior scaling parameter for indirect recon.

        Scales lambda_R to ensure consistency between direct
        (chromophore space) and indirect (wavelength space) methods. Uses extinction
        coefficients to relate chromophore regularization strength to OD regularization.

        Returns:
            lambda_R_indirect : xr.DataArray
            Wavelength-specific parameter with dimension (wavelength,).
            Scaled to match direct method's effective regularization strength.

        """

        # FIXME catch earlier?
        if self.lambda_R_conc is None:
            return xr.DataArray(
                np.ones(len(self._wavelengths)),
                dims=["wavelength"],
                coords={"wavelength": self._wavelengths},
            )

        Adots = [
            A.transpose("channel", "vertex", "wavelength") for A in _as_list(self.Adot)
        ]

        # extinction coefficients. dims: (chromo, wavelength)
        conc2mua = nirs.get_extinction_coefficients("prahl", self._wavelengths)
        conc2mua = conc2mua.pint.dequantify()  # FIXME: check units

        # dims: (flat_channel, flat_vertex)
        A_stacked = _concat_flat_channels(
            [fwm.ForwardModel.compute_stacked_sensitivity(A) for A in Adots]
        )

        # dims: (flat_vertex,)
        R_direct = self.lambda_R_conc * self._calculate_prior_R(A_stacked)

        # maximum prior variance of the brain vertices for each chromophore
        is_brain = R_direct.is_brain.values
        flat_chromo = R_direct.chromo.values
        R_direct_max = xr.DataArray(
            [
                R_direct.values[is_brain & (flat_chromo == chromo)].max()
                for chromo in conc2mua.chromo.values
            ],
            dims=["chromo"],
            coords={"chromo": conc2mua.chromo.values},
        )

        # var(mua_wl) = sum_c eps[c, wl]^2 var(conc_c) for independent chromophores
        # dims: (wavelength,)
        R_indirect_converted = xr.dot(conc2mua**2, R_direct_max, dim="chromo")

        # the sensitivities of all channels. dims: (flat_channel, vertex)
        A_flat = _concat_flat_channels(
            [
                fwm.stack_flat_channel(A)
                .reset_index("flat_channel")
                .transpose("flat_channel", ...)
                for A in Adots
            ]
        )

        lambda_R_indirect = []
        for wl in self._wavelengths:
            # the prior of the channels at this wavelength. dims: (vertex,)
            R_indirect_wl = self._calculate_prior_R(
                A_flat.isel(flat_channel=A_flat.wavelength.values == wl)
            )
            R_indirect_wl_max = R_indirect_wl.values[A_flat.is_brain.values].max()
            lambda_R_indirect.append(
                float(R_indirect_converted.sel(wavelength=wl)) / R_indirect_wl_max
            )

        lambda_R_indirect = xr.DataArray(
            lambda_R_indirect,
            dims=["wavelength"],
            coords={"wavelength": self._wavelengths},
        )

        return lambda_R_indirect
