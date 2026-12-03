"""Implements the discriminative mSPoC (dmSPoC) algorithm for multimodal data."""

import warnings

import numpy as np
import xarray as xr

from cedalion import cite
from cedalion.sigdecomp.multimodal.utils import (
    embed_lags,
    shrink_cov,
)
from cedalion.sigdecomp.multimodal.solvers import factorize_metric, solve_filter
from cedalion.sigdecomp.multimodal.mspoc import mSPoC, epoch_covariances, deflate



# Ridge for Czz, which is singular by construction (rank = N_classes - 1)
RIDGE_Z = 1e-6

# Guard for the std's that rescale the two bandpower terms (see one_unit_algorithm)
EPS = 1e-12


class dmSPoC(mSPoC):
    """Discriminative mSPoC = mSPoC with two class-driven decomposition terms.

    Extends mSPoC with a third, supervised view Z: the centered class indicators of
    each epoch. On top of the mSPoC coupling between the temporally embedded bandpower
    of Sx = Wx.T @ X and the time course of Sy = Wy.T @ Y, the objective also rewards
    components whose bandpower, and whose Y source, separate the classes. The
    objective maximized for one component is

        L = a1 <hphi_x sy> + a2 <phi_x sz> + a3 <sy sz>

    with phi_x the epoch bandpower of Sx, hphi_x its temporal filtering by Wt,
    sz = Wz.T @ Z the class score, and a1, a2, a3 the weights (see one_unit_algorithm).
    The first term is mSPoC, the second reduces to CSP in the binary case, and the
    third to Fisher LDA. The relative weight of the three is set by weights, and
    weights = (1, 0, 0) recovers plain mSPoC exactly.

    Because the second term pairs the UNSHIFTED bandpower with the labels, the time
    lags must include 0.

    Wz is a training-only filter: at test time the labels are what is being predicted,
    so transform uses Wx, Wt, and Wy only, exactly as in mSPoC. Wz is instead read as
    the class contrast the component found, e.g. wz ~ (+1.5, -0.5, -0.5, -0.5) is
    "class 1 against the other three". A single component separates one direction in
    label space, not all classes, so at most N_classes - 1 components carry distinct
    contrasts. The label view is not deflated between components, so two components
    may land on the same contrast with different cortical sources.

    See mSPoC for the shapes and time-domain requirements of X and Y, which are
    unchanged, and for the inherited transform, build_spatial_patterns, epoch_mapping,
    crop_padding, set_time_lags and validation methods.

    Args:
        N_components (int): Number of component pairs the algorithm will find.
        time_lags (list): List of time lags to consider in the temporal embedding, and
            it must include 0. Either these or the lag_name dim of a pre-embedded X in
            fit must be given, not both. Duplicated lags are removed with a warning.
        weights (list of 3 floats): Relative weights (w1, w2, w3) of the coupling, the
            EEG-discriminative, and the Y-discriminative term. Non-negative, not all
            zero, and normalized internally to sum one. Defaults to (1, 1, 1).
        N_restarts (int): Number of times the algorithm is repeated.
        max_iter (int): Maximum number of iterations.
        tol (float): Tolerance value used for convergence criterion when comparing
            the absolute correlations of consecutive runs.
        random_state (int, optional): Seed for the random initialization of the
            filters and the "orthogonal" deflation bases, making fits reproducible.
            Defaults to None (not reproducible).
        l1_reg (float or list of floats): Relative L1 thresholds kappa_x and kappa_y of
            the wx and wy steps, each in [0, 1). If a single float is provided, then
            kappa_x = kappa_y. Defaults to 0 (no sparsity). The wz step is never
            sparsified: dropping an entry there would drop a class.
        l2_reg (float, str, or list): Shrinkage intensities gamma_x and gamma_y of the
            metrics Cxx and Cyy, each a number in [0, 1], or "lw" / "auto" to estimate
            it with Ledoit-Wolf. If a single value is provided, then gamma_x = gamma_y.
            Defaults to 0 (no shrinkage). Czz always gets a fixed small ridge instead.
        n_units (int, optional): Number of units used by Ledoit-Wolf to estimate the
            variance of the covariance. Defaults to None, i.e. the number of trials if
            trials are given in fit, otherwise one unit per epoch.
        deflation (str): Deflation method for further components (see mspoc.deflate),
            "orthogonal" or "schur". Defaults to "schur".
        power_window (float, optional): Length (in time units) of the epochs where the
            bandpower is estimated, at least one sampling period of Y. If None,
            defaults to one sampling period of Y (non-overlapping epochs).
        class_window_x (tuple, optional): (start, end), in the time units of Y, of the
            epochs the X-discriminative term looks at. The class score is zeroed
            outside it, so the term becomes the covariance between the class score
            and the window-mean bandpower of each trial (see one_unit_algorithm).
            Needs trial-structured data. Defaults to None (the whole trial).
        class_window_y (tuple, optional): Same for the Y-discriminative term.
            Defaults to None (the whole trial).

    Attributes:
        Wx (DataArray): Spatial filters of X, dims (featureX_name, dmSPoC_X).
        Wy (DataArray): Spatial filters of Y, dims (featureY_name, dmSPoC_Y).
        Wt (DataArray): Temporal filters over the lagged bandpower, dims (lag_name,
            dmSPoC_T).
        Wz (DataArray): Class scoring filters, dims (class_name, dmSPoC_Z). Not used
            by transform (see above).
        corrs (DataArray): The three correlations of each component, dims ("term",
            "component") with term in ("coupling", "x_class", "y_class"). Their signs
            are a gauge, so read their magnitudes (see one_unit_algorithm).
        classes (ndarray): Sorted unique class labels, i.e. the coords of Wz.
        Ax, Ay (DataArray): Spatial patterns, populated by build_spatial_patterns. No
            pattern is computed for Wz.
        time_lags, N_lags, lag_name, optimal_shift, gamma_x, gamma_y: as in mSPoC.
    """

    def __init__(
        self,
        N_components: int = None,
        time_lags=None,
        weights: list[float] = (1.0, 1.0, 1.0),
        N_restarts: int = 2,
        max_iter: int = 200,
        tol: float = 1e-5,
        random_state: int | None = None,
        l1_reg: float | list[float, float] = 0,
        l2_reg: float | str | list = 0,
        n_units: int | None = None,
        deflation: str = "schur",
        power_window: float | None = None,
        class_window_x: tuple[float, float] | None = None,
        class_window_y: tuple[float, float] | None = None,
    ):
        super().__init__(
            N_components=N_components,
            time_lags=time_lags,
            N_restarts=N_restarts,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            l1_reg=l1_reg,
            l2_reg=l2_reg,
            n_units=n_units,
            deflation=deflation,
            power_window=power_window,
        )
        # Relative weights of the three terms, normalized to sum one
        self.weights = validate_weights(weights)

        # Windows of the two discriminative terms (validated in fit, against the trials)
        self.class_window_x = class_window_x
        self.class_window_y = class_window_y

        # Label view: dimension labels, filters, and the correlations per component
        self.class_name = "class"
        self.latent_featureZ_name = self.__class__.__name__ + "_Z"
        self.Wz = None
        self.classes = None
        self.corrs = None

    def fit(
        self,
        X: xr.DataArray,
        Y: xr.DataArray,
        labels,
        featureX_name: str = "channel",
        featureY_name: str = "channel",
        trial_name: str | None = None,
        lag_name: str | None = None,
    ):
        """Train dmSPoC model on datasets X and Y with class labels.

        Same flow as mSPoC.fit, with the label view Z built from labels after the
        epochs are fixed, and the extra filter Wz returned by the solver. After
        training, Wx, Wy, Wt, Wz, classes, and corrs are updated.

        Args:
            X (DataArray): Input data for modality X. Expected to have dimensions
                ([lag_name], [trial_name], sample_name, featureX_name).
            Y (DataArray): Input data for modality Y. Expected to have dimensions
                ([trial_name], sample_name, featureY_name).
            labels (array-like): Class label of each trial if trial_name is given,
                otherwise of each sample of Y (see build_label_view).
            featureX_name (str): Name of the feature dimension for X.
            featureY_name (str): Name of the feature dimension for Y.
            trial_name (str, optional): Label for trial dimension, defaults to None.
                Epochs and time lags are kept within trials, then trials are pooled.
            lag_name (str, optional): Label of the lag dimension if X is already
                temporally embedded. Its coords (in time units) are used as time
                lags, so time_lags must not be given at initialization. Defaults to
                None.

        Raises:
            ValueError: If the time lags do not include 0, or if a class window is
                invalid (see validate_class_window).
        """

        cite("Dahne2013")
        # Labels for sample and feature directions
        self.sample_name = "time"
        self.featureX_name = featureX_name
        self.featureY_name = featureY_name
        self.trial_name = trial_name

        # Validate inputs, ordered as (..., sample_name, feature_name)
        X, Y = self.validate_inputs_fit(X, Y, trial_name, lag_name)

        # Validated time lags, from time_lags or from the pre-computed lag dim
        self.set_time_lags(X, lag_name)

        # We need lag 0 for the discriminative X term
        if self.time_lags[0] != 0:
            raise ValueError(
                "dmSPoC needs lag 0 among the time lags, since the discriminative X "
                f"term uses the unshifted bandpower, but the smallest lag is "
                f"{self.time_lags[0]}.")

        # Time-embedded X (or the pre-computed lags), dims (lag, [trial], time, feature)
        X = embed_lags(X, self.time_lags, lag_name, self.lag_name)

        # Defaults power_window to one sampling period of Y, if not given
        dty = (Y.time[1] - Y.time[0]).item()
        self.power_window = self.power_window or dty

        # Drop the Y samples whose epochs overlap the zero padding of a raw X
        # (avoids artificial, biased, lower powers)
        if lag_name is None:
            Y = self.crop_padding(X, Y)

        # Validate and build Label view, once the epochs are final, dims (NE, N_classes)
        Z, self.classes = build_label_view(labels, Y, trial_name, self.sample_name)

        # Epoch masks of the two discriminative terms: 1 inside their window, 0 outside
        self.class_window_x = validate_class_window(
            self.class_window_x, Y, trial_name, self.sample_name)
        self.class_window_y = validate_class_window(
            self.class_window_y, Y, trial_name, self.sample_name)
        mx = class_window_mask(self.class_window_x, Y, trial_name, self.sample_name)
        my = class_window_mask(self.class_window_y, Y, trial_name, self.sample_name)

        # Run main algorithm for filter estimation
        Wx, Wy, Wz, Wt, corrs = self.estimate_filters(X, Y, Z, mx, my)

        # Convert back to xarray with the right dimensions and coordinates
        self.Wx, self.Wy, self.Wt = self.convert_filters_to_DataArray(Wx, Wy, Wt, X, Y)
        self.Wz, self.corrs = self.convert_label_outputs_to_DataArray(Wz, corrs)

        # Lag where |Wt| peaks (the sign of Wt carries the sign of the coupling)
        self.optimal_shift = self.time_lags[np.argmax(np.abs(Wt), axis=0)]

    def estimate_filters(
        self,
        X: xr.DataArray,
        Y: xr.DataArray,
        Z: np.ndarray,
        mx: np.ndarray,
        my: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        """Estimate the filters Wx, Wy, Wz, and Wt from the epochs of X, Y, and Z.

        Same structure as mSPoC.estimate_filters: one component at a time via the
        one-unit algorithm, further components via deflation of Wx and Wy. The label
        view is NOT deflated, so every component searches the full class space. 

        It's WORTH NOTING that Y and Sx bandpower are not centered per trial, but over 
        the entire epochs (pooled over trials). This is intentional, since any per-trial
        z-scoring or whole-trial demeaning of these quantities would silently set the 
        discriminative terms to zero, and the algorithm would reduce to mSPoC!

        Components are ranked by the sign-invariant score weights @ |corrs|, 
        and is therefore comparable across components (see one_unit_algorithm).

        Args:
            X (DataArray): Time-embedded X, with dims (lag_name, [trial_name],
                sample_name, featureX_name).
            Y (DataArray): Y at the epochs, with dims ([trial_name], sample_name,
                featureY_name).
            Z (ndarray): Centered class indicators at the epochs, shape
                (NE, N_classes).
            mx, my (ndarray): Epoch masks of the X- and Y-discriminative terms, 1
                inside their class window and 0 outside, shape (NE,).

        Returns:
            tuple: A tuple (Wx, Wy, Wz, Wt, corrs) with shapes (Nx, N_components),
            (Ny, N_components), (N_classes, N_components), (N_lags, N_components),
            and (3, N_components).
        """

        # A new generator on each fit, so every fit is reproducible on its own
        rng = np.random.default_rng(self.random_state)

        N_lags, Nx, Ny, Nz = X.shape[0], X.shape[-1], Y.shape[-1], Z.shape[1]

        # Covariances of X in each epoch (one per Y sample), (lag, [trial], NE, Nx, Nx)
        epochs = self.epoch_mapping(X, Y)
        Cxxe = epoch_covariances(X.data, epochs)

        # Pool the epochs over trials (trial-major, the same for X, Y, and Z)
        Cxxe = Cxxe.reshape(N_lags, -1, Nx, Nx)
        Y_epochs = Y.data.reshape(-1, Ny)
        NE = len(Y_epochs)

        # Center Y over the epochs (Z is already centered by build_label_view)
        Y_epochs = Y_epochs - Y_epochs.mean(axis=0)

        # Metrics of the wx, wy, and wz steps, over the (lagged) epochs
        Cxx = Cxxe.mean(axis=(0, 1))
        Cyy = (Y_epochs.T @ Y_epochs) / NE
        Czz = (Z.T @ Z) / NE

        # Ledoit-Wolf units: the trials, or the epochs, by default
        if self.n_units is not None:
            n_units = self.n_units
        else:
            n_units = self.Nkx if self.Nkx is not None else NE
        # L2 penalty: shrinkage towards the scaled identity (given, or Ledoit-Wolf)
        self.gamma_x = self.gamma_y = 0.0
        if self.l2_reg[0]:
            # Samples of X ordered by trial, so that contiguous units are trials
            X_samples = np.moveaxis(X.data, 0, -2).reshape(-1, Nx)
            Cxx, self.gamma_x = shrink_cov(
                Cxx, self.l2_reg[0], X=X_samples, n_units=n_units
            )
        if self.l2_reg[1]:
            Cyy, self.gamma_y = shrink_cov(
                Cyy, self.l2_reg[1], X=Y_epochs, n_units=n_units
            )
        # Czz is singular by construction, so it always gets its small ridge
        Czz, _ = shrink_cov(Czz, RIDGE_Z)

        # Singular metrics would amplify numerical noise in the wx and wy steps
        for C, name in ((Cxx, "X"), (Cyy, "Y")):
            eigvals = np.linalg.eigvalsh(C)
            if eigvals[0] < 1e-10 * eigvals[-1]:
                raise ValueError(
                    f"The covariance of {name} is singular (rank-deficient data), so "
                    "dmSPoC is not reliable. Use a non-zero l2_reg.")

        # L1 sub-problems use FISTA (inside majorization-minimization for wx)
        if self.l1_reg[0] or self.l1_reg[1]:
            cite("beck_fast_2009")
            cite("odonoghue_adaptive_2015")
        if self.l1_reg[0]:
            cite("sriperumbudur_majorization-minimization_2011")

        # Initialize filters
        Wx = np.zeros([Nx, self.N_components])
        Wy = np.zeros([Ny, self.N_components])
        Wz = np.zeros([Nz, self.N_components])
        Wt = np.zeros([N_lags, self.N_components])
        corrs = np.zeros([3, self.N_components])

        for i in range(self.N_components):
            # Deflate the problem w.r.t. the filters found so far (see mspoc.deflate)
            if i == 0:  # (no deflation for first component)
                Bx = np.eye(Nx)
                By = np.eye(Ny)
                Cxxe_i = Cxxe
                Y_i = Y_epochs
                Cxx_i = Cxx
                Cyy_i = Cyy
            else:
                Bx, By, Cxxe_i, Y_i, Cxx_i, Cyy_i = deflate(
                    Wx[:, :i], Wy[:, :i], Cxxe, Y_epochs, Cxx, Cyy, rng, self.deflation
                )
            # Run one-unit algorithm in the deflated space (Z is never deflated)
            corrs[:, i], wx, wy, wz, wt = self.one_unit_algorithm(
                Cxxe_i, Y_i, Z, mx, my, Cxx_i, Cyy_i, Czz, rng
            )
            # Project into original space
            Wx[:, i] = Bx @ wx
            Wy[:, i] = By @ wy
            Wz[:, i] = wz
            Wt[:, i] = wt

        # Order components in descending sign-invariant score
        scores = self.weights @ np.abs(corrs)
        order = np.argsort(scores)[::-1]
        Wx = Wx[:, order]
        Wy = Wy[:, order]
        Wz = Wz[:, order]
        Wt = Wt[:, order]
        corrs = corrs[:, order]

        return Wx, Wy, Wz, Wt, corrs

    def one_unit_algorithm(self, Cxxe, Y, Z, mx, my, Cxx, Cyy, Czz, rng):
        """Run the one-unit algorithm of dmSPoC to compute one single set of filters.

        The filters wt, wy, wz, and wx are updated one at a time, each as the solution
        of a single-filter sub-problem (see solvers.solve_filter). Writing phi_x for
        the epoch bandpower of wx' X at lag 0, Phi_x for its lagged copies,
        hphi_x = wt' Phi_x, sy = Y wy, and sz = Z wz, the objective is

            L = a1 <hphi_x sy> + a2 <phi_x sz> + a3 <sy sz>

        and the four sub-problems are

        - wt: linear problem, c = <Phi_x sy>, with metric I (unit norm). Only the
          first term involves wt, so this step is identical to mSPoC.
        - wy: linear problem, c = <Y (a1 hphi_x + a3 sz)>, with metric Cyy and
          relative L1 threshold kappa_y. The two terms that involve wy differ only in
          their target, so they merge into one composite target.
        - wz: linear problem, c = <Z (a2 phi_x + a3 sy)>, with metric Czz. Same merge.
        - wx: quadratic problem, A = <(a1 wt (x) sy + a2 e_0 (x) sz) Cxxe>, with metric
          Cxx (SPoC) and relative L1 threshold kappa_x. Both terms are quadratic in wx
          and scatter onto the same epoch covariances, so they merge into one weight
          array over (lag, epoch), with e_0 selecting lag 0 for the label term.

        The weights a1 = w1 / std(hphi_x), a2 = w2 / std(phi_x), and a3 = w3 put the
        three terms on a common scale: sy and sz already have unit variance through
        their metrics, while the bandpower does not. They are frozen during a sweep and
        refreshed at the top of the next one, so within a sweep each sub-problem is
        exactly the globally optimal step of one fixed objective, while across sweeps
        the objective drifts slightly. Convergence is therefore a self-consistent
        point, not the maximum of one fixed function, and it is local: the joint
        problem is non-convex, which is what the restarts are for.

        With class windows, the class score enters each discriminative term through
        its epoch mask, i.e. sz is replaced by mx * sz and my * sz in the second and
        third term, and likewise in every target above. Since Z is centered over the
        trials, the masked term is the covariance between the class score of each
        trial and its window-mean bandpower (or Y source):

            <phi_x (mx sz)> = (n_W / NE) sum_k sz_k phibar_x,k

        with n_W the epochs per trial inside the window. The reported x_class and
        y_class correlations are still taken over all epochs, so they shrink with
        the window, and so does their weight in restart selection and ranking.

        The wx step takes the eigenvector with the largest |eigenvalue| rather than the
        largest signed one, as in mSPoC. The signs of the three correlations are a
        gauge and not information: wt flips the first, wy the first and third, and wz
        the second and third, so all eight sign patterns are reachable and the
        all-positive one can always be restored afterwards. Convergence, restart
        selection and component ranking therefore all use |correlation|, which also
        keeps a sign oscillation from reading as non-convergence.

        Args:
            Cxxe (ndarray): Covariances of the lagged copies of X within each epoch,
                shape (N_lags, NE, Nx, Nx), with lag 0 first.
            Y (ndarray): Y at the epochs, centered, shape (NE, Ny).
            Z (ndarray): Class indicators at the epochs, centered, shape (NE, Nz).
            mx, my (ndarray): Epoch masks of the X- and Y-discriminative terms, shape
                (NE,). All ones without class windows.
            Cxx (ndarray): Metric of the wx step, i.e. the (shrunk) covariance of X
                averaged over the epochs, shape (Nx, Nx).
            Cyy (ndarray): Metric of the wy step, i.e. the (shrunk) covariance of Y
                over the epochs, shape (Ny, Ny).
            Czz (ndarray): Metric of the wz step, i.e. the ridged covariance of Z over
                the epochs, shape (Nz, Nz).
            rng (Generator): Random generator for the initialization of the filters.

        Returns:
            tuple: A tuple (rho, wx, wy, wz, wt) with the three correlations
                (coupling, x-class, y-class) and the filters of the best restart.
        """

        N_lags, Nx = Cxxe.shape[0], Cxxe.shape[-1]
        Ny, Nz, NE = Y.shape[1], Z.shape[1], Y.shape[0]
        w1, w2, w3 = self.weights

        # phi[l, n] = wx' Cxxe[l, n] wx = <Cxxe[l, n], wx wx'> => flatten once for efficiency
        Cxxe_flat = Cxxe.reshape(-1, Nx * Nx)

        def embedded_power(wx):
            """Epoch-wise power of wx' X, lagged and centered (N_lags, NE)."""
            Phi_x = (Cxxe_flat @ np.outer(wx, wx).ravel()).reshape(Cxxe.shape[:2])
            Phi_x = Phi_x - Phi_x.mean(axis=1, keepdims=True)
            return Phi_x

        # Metrics identical for every sub-problem: check/factorize only once here
        metric_x, metric_y, metric_z = factorize_metric(Cxx), factorize_metric(Cyy), factorize_metric(Czz)

        # To keep track of best model
        score_best = 0.0
        rho_best = wx_best = wy_best = wz_best = wt_best = None
        for _ in range(self.N_restarts):
            # Initialize random filters
            wx = rng.standard_normal(Nx)
            wy = rng.standard_normal(Ny)
            wz = rng.standard_normal(Nz)
            wt = rng.standard_normal(N_lags)
            # wy, wz, and wt are normalized from the start
            wy = wy / np.sqrt(wy @ Cyy @ wy)
            wz = wz / np.sqrt(wz @ Czz @ wz)
            wt = wt / np.linalg.norm(wt)
            Phi_x = embedded_power(wx)
            # For convergence condition
            converged = False
            rho_old = np.full(3, np.inf)
            for _ in range(self.max_iter):
                # Zero-lag Sx bandpower is required for X discriminative term
                phi_x = Phi_x[0]
                # Term weights, scaled by corresponding term variances (frozen at each iteration)
                a1 = w1 / (np.std(wt @ Phi_x) + EPS)
                a2 = w2 / (np.std(phi_x) + EPS)
                a3 = w3
                # Temporal filter wt (linear problem, unit norm)
                sy = Y @ wy
                ct = Phi_x @ sy / NE
                wt = solve_filter(c=ct)
                # Spatial filter wy (linear problem, metric Cyy)
                cy = Y.T @ (a1 * (wt @ Phi_x) + a3 * my * (Z @ wz)) / NE
                wy = solve_filter(c=cy, kappa=self.l1_reg[1], w_init=wy, metric=metric_y)
                sy = Y @ wy
                # Class filter wz (linear problem, metric Czz)
                cz = Z.T @ (a2 * mx * phi_x + a3 * my * sy) / NE
                # If w2 = w3 = 0 => wz drops out of L => plain mSPoC
                if np.abs(cz).max() > EPS:
                    wz = solve_filter(c=cz, metric=metric_z)
                sz = Z @ wz
                # Spatial filter wx (quadratic problem, metric Cxx). 
                # Both terms, coupling and label, merge into one (lag, epoch) weight array
                G = a1 * np.outer(wt, sy)
                G[0] += a2 * mx * sz # label term affects lag 0 only, inside its window
                Ax = np.tensordot(G, Cxxe, axes=2) / NE
                # Largest |eigenvalue|: the polarity is arbitrary, wy and wz absorb it
                wx = solve_filter(A=Ax, kappa=self.l1_reg[0], select="abs", metric=metric_x)
                # Epoch-wise bandpower with temporal embedding
                Phi_x = embedded_power(wx)
                # Compute the three correlations
                phi_x = Phi_x[0]
                rho = np.array([ 
                    np.corrcoef(wt @ Phi_x, sy)[0, 1],  # coupling term
                    np.corrcoef(phi_x, mx * sz)[0, 1],  # discriminative X term
                    np.corrcoef(sy, my * sz)[0, 1],     # discriminative Y term
                    ])
                # Check for convergence (on magnitudes, since the signs are a gauge)
                if np.max(np.abs(np.abs(rho) - np.abs(rho_old))) < self.tol:
                    converged = True
                    break
                rho_old = rho

            # Best converged model via score = weighted sum of the 3 sign-invariant terms
            score = self.weights @ np.abs(rho)
            if converged and score > score_best:
                score_best = score
                rho_best, wx_best, wy_best, wz_best, wt_best = rho, wx, wy, wz, wt

        if wx_best is None:
            warnings.warn(
                f"dmSPoC did not converge in any of the {self.N_restarts} restarts "
                "(reached maximum number of iterations). Returning last computed "
                "filters and correlations.",
                stacklevel=4,
            )
            rho_best, wx_best, wy_best, wz_best, wt_best = rho, wx, wy, wz, wt

        return rho_best, wx_best, wy_best, wz_best, wt_best

    def convert_label_outputs_to_DataArray(
        self,
        Wz: np.ndarray,
        corrs: np.ndarray,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Convert the class filters Wz and the correlations from numpy to DataArray.

        Args:
            Wz (ndarray): Class scoring filters, shape (N_classes, N_components).
            corrs (ndarray): The three correlations of each component, shape
                (3, N_components).

        Returns:
            tuple: A tuple (Wz, corrs) with dims (class_name, latent_featureZ_name)
                and ("term", "component").
        """

        component_name_z = [f"Sz{i + 1}" for i in range(self.N_components)]
        component_name = [f"C{i + 1}" for i in range(self.N_components)]

        Wz_xr = xr.DataArray(
            Wz,
            coords={
                self.class_name: self.classes,
                self.latent_featureZ_name: component_name_z,
            },
        )

        corrs_xr = xr.DataArray(
            corrs,
            coords={
                "term": ["coupling", "x_class", "y_class"],
                "component": component_name,
            },
        )

        return Wz_xr, corrs_xr


def validate_weights(weights) -> np.ndarray:
    """Check the three objective weights and normalize them to sum one.

    Args:
        weights (array-like): The three weights (w1, w2, w3) of the X-Y coupling, the
            X-discriminative, and the Y-discriminative term.

    Returns:
        ndarray: The validated weights, scaled to sum one.

    Raises:
        ValueError: If there are not three weights, if any is negative, or if they are
            all zero.
    """
    weights = np.asarray(weights, dtype=float)

    if weights.shape != (3,):
        raise ValueError(f"weights must have three entries, but got {weights.shape}.")
    if np.any(weights < 0):
        raise ValueError(f"weights must be non-negative, but got {weights}.")
    if weights.sum() <= 0:
        raise ValueError("weights cannot be all zero.")

    # Only the ratios matter, so fix the overall scale for comparable objectives
    weights = weights / weights.sum()

    return weights


def build_label_view(
    labels,
    Y: xr.DataArray,
    trial_name: str | None,
    sample_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the centered class indicators of each epoch, i.e. the label view Z.

    Each epoch gets a one-hot row of its class, and the columns are then centered over
    the epochs. The centering is what makes Z rank N_classes - 1: the all-ones
    direction scores every class alike, so it carries no information and is removed
    (see RIDGE_Z). The rows follow the same trial-major order as Y.reshape(-1, Ny).

    With a trial dimension there is one label per trial, which is repeated over its
    samples. Without one there is one label per sample of Y before cropping, and the
    leading labels dropped by crop_padding are discarded here as well.

    Args:
        labels (array-like): Class label of each trial, or of each sample of Y.
        Y (DataArray): Y at the epochs, after cropping.
        trial_name (str, optional): Label for the trial dimension of Y.
        sample_name (str): Label for the sample dimension of Y.

    Returns:
        tuple: A tuple (Z, classes) with the centered indicators, shape
            (NE, N_classes), and the sorted unique labels.

    Raises:
        ValueError: If there are fewer than two classes, or if the number of labels
            does not match the number of trials (or of samples).
    """

    labels = np.asarray(labels)
    classes, index = np.unique(labels, return_inverse=True)
    Nty = Y.sizes[sample_name]

    if len(classes) < 2:
        raise ValueError(f"labels must have at least two classes, but got {classes}.")

    # One-hot encoding of the class of each trial, or of each sample
    Z = np.eye(len(classes))[index]

    if trial_name is not None:
        Nk = Y.sizes[trial_name]
        if len(labels) != Nk:
            raise ValueError(
                f"labels must have one entry per trial ({Nk}), but got {len(labels)}."
            )
        # Trial-major, so that the rows match Y.reshape(-1, Ny)
        Z = np.repeat(Z, Nty, axis=0)
    else:
        if len(labels) < Nty:
            raise ValueError(
                f"labels must have at least one entry per sample of Y ({Nty}), but "
                f"got {len(labels)}."
            )
        # crop_padding only drops leading samples, so keep the last ones
        Z = Z[-Nty:]

    # Center over the epochs
    Z = Z - Z.mean(axis=0)

    return Z, classes


def validate_class_window(
    window,
    Y: xr.DataArray,
    trial_name: str | None,
    sample_name: str,
) -> tuple[float, float] | None:
    """Check a class window against the trials of Y.

    Args:
        window (tuple, optional): (start, end) in the time units of Y, or None.
        Y (DataArray): Y at the epochs, after cropping.
        trial_name (str, optional): Label for the trial dimension of Y.
        sample_name (str): Label for the sample dimension of Y.

    Returns:
        tuple: The window as (start, end) floats, or None if no window is given.

    Raises:
        ValueError: If a window is given without trials, if it is not a (start, end)
            pair with start < end, if it exceeds the time span of the trials, or if it
            contains no sample of Y.
    """
    if window is None:
        return None

    # Times relative to each trial only exist with a trial dimension
    if trial_name is None:
        raise ValueError(
            "Class windows need trial-structured data, but trial_name is None.")

    if len(window) != 2 or not window[0] < window[1]:
        raise ValueError(f"A class window must be (start, end) with start < end, but got {window}.")
    window = (float(window[0]), float(window[1]))

    # The window must lie within the trial span (after crop_padding, if any)
    t = Y[sample_name].values
    if window[0] < t[0] or window[1] > t[-1]:
        raise ValueError(
            f"Class window {window} exceeds the time span of the trials, [{t[0]}, {t[-1]}].")
    if not np.any((t >= window[0]) & (t <= window[1])):
        raise ValueError(f"Class window {window} contains no sample of Y.")

    return window


def class_window_mask(
    window: tuple[float, float] | None,
    Y: xr.DataArray,
    trial_name: str | None,
    sample_name: str,
) -> np.ndarray:
    """Epoch mask of a discriminative term: 1 inside the class window, 0 outside.

    The rows follow the same trial-major order as Y.reshape(-1, Ny) and Z. Without a
    window, every epoch is kept, which recovers the unwindowed term.

    Args:
        window (tuple, optional): Validated (start, end), or None.
        Y (DataArray): Y at the epochs, after cropping.
        trial_name (str, optional): Label for the trial dimension of Y.
        sample_name (str): Label for the sample dimension of Y.

    Returns:
        ndarray: The mask, shape (NE,).
    """
    Nk = Y.sizes[trial_name] if trial_name is not None else 1
    t = Y[sample_name].values

    if window is None:
        inside = np.ones(len(t), dtype=bool)
    else:
        inside = (t >= window[0]) & (t <= window[1])

    # Same time mask for every trial
    mask = np.tile(inside, Nk).astype(float)
    return mask
