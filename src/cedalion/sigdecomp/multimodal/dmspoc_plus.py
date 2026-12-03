"""dmSPoC+: dmSPoC with trial-level class terms and optional deflation of the label view.

Sandbox for exploring dmSPoC variants. The original dmspoc.py is left untouched.
"""

import warnings

import numpy as np
import xarray as xr

from cedalion.sigdecomp.multimodal.utils import shrink_cov
from cedalion.sigdecomp.multimodal.solvers import factorize_metric, solve_filter
from cedalion.sigdecomp.multimodal.mspoc import mSPoC, epoch_covariances, deflate
from cedalion.sigdecomp.multimodal.dmspoc import dmSPoC, RIDGE_Z, EPS


class dmSPoCPlus(dmSPoC):
    """dmSPoC whose class terms act on trial-level responses instead of single epochs.

    In dmSPoC the two class terms correlate every epoch (one per Y sample, pooled over
    trials) with the class indicator of its trial. Most of the epoch-wise variance is
    the within-trial time course, which is shared by all classes, so the class
    correlations stay small and their gradients are dominated by it. Here each trial
    is first summarized by its mean response in a window, i.e. the kind of feature a
    downstream classifier sees, and the class terms become correlations over trials.
    For trial k, with W_x and W_y the class windows,

        Cbar_k = mean_{t in W_x} Cxx(k, t)       (lag 0 epoch covariances of X)
        ybar_k = mean_{t in W_y} Y(k, t)

    and, writing phibar_k = wx' Cbar_k wx, sybar_k = wy' ybar_k, and sz_k = wz' z_k,

        L = a1 <hphi_x sy>_epochs + a2 <phibar sz>_trials + a3 <sybar sz>_trials

    The coupling term is unchanged (mSPoC). The second term is a CSP-like contrast of
    the window covariances, the third an LDA-like contrast of the window means.

    With deflate_z=True, the label view is deflated as well: each new component
    searches only the class contrasts uncorrelated (over trials) with the ones already
    found, so the first N_classes - 1 components point to different discriminant
    directions. The label space is then exhausted, and any further component is a
    plain mSPoC component (Wz = 0, class correlations = 0).

    Requires trial-structured data (trial_name in fit). Everything else, including
    transform and build_spatial_patterns, is inherited from dmSPoC / mSPoC.

    Args:
        class_window_x (tuple): (start, end) of the window, in the time units of Y,
            averaged for the EEG class term. Defaults to (0, 14).
        class_window_y (tuple): (start, end) of the window averaged for the Y class
            term. Defaults to (0, 16).
        deflate_z (bool): Whether to deflate the label view between components.
            Defaults to False.
        n_pca_y (int, optional): If given, Y is reduced to its top n_pca_y principal
            components (over the training epochs) before the filters are searched, and
            Wy is mapped back to the original features. Fewer free parameters for the
            Y class term, which otherwise overfits with many parcels and few trials.
            l1_reg on Y then acts in PCA space, so Wy is no longer sparse in parcels.
            Defaults to None (no reduction).
        **kwargs: All other arguments of dmSPoC (N_components, weights, l1_reg, ...).
    """

    def __init__(self, class_window_x=(0, 14), class_window_y=(0, 16), deflate_z=False, n_pca_y=None, **kwargs):
        super().__init__(**kwargs)
        self.class_window_x = tuple(class_window_x)
        self.class_window_y = tuple(class_window_y)
        self.deflate_z = deflate_z
        self.n_pca_y = n_pca_y

    # ==================== FILTER ESTIMATION ====================

    def estimate_filters(self, X: xr.DataArray, Y: xr.DataArray, Z: np.ndarray, mx=None, my=None):
        """Estimate Wx, Wy, Wz, and Wt, as dmSPoC.estimate_filters but with trial-level
        class terms (and, optionally, a deflated label view).

        Args:
            X (DataArray): Time-embedded X, dims (lag_name, trial_name, sample_name,
                featureX_name).
            Y (DataArray): Y at the epochs, dims (trial_name, sample_name,
                featureY_name).
            Z (ndarray): Centered class indicators at the epochs, shape (NE, N_classes).
            mx, my: dmSPoC's epoch masks, passed by the inherited fit. Unused, since the
                class windows act on the trial-level views here.

        Returns:
            tuple: (Wx, Wy, Wz, Wt, corrs), as in dmSPoC.estimate_filters.
        """
        if self.trial_name is None:
            raise ValueError("dmSPoCPlus needs trial-structured data (trial_name in fit).")

        rng = np.random.default_rng(self.random_state)

        # Optional PCA of Y over the (training) epochs: wy is then searched among its top components
        V = None
        if self.n_pca_y is not None:
            V = pca_basis(Y.data.reshape(-1, Y.shape[-1]), self.n_pca_y)
            Y = xr.dot(Y, xr.DataArray(V, dims=(self.featureY_name, "pc")), dim=self.featureY_name)
            Y = Y.rename(pc=self.featureY_name).transpose(self.trial_name, self.sample_name, self.featureY_name)

        N_lags, Nx, Ny, Nz = X.shape[0], X.shape[-1], Y.shape[-1], Z.shape[1]
        Nk, Nty = Y.sizes[self.trial_name], Y.sizes[self.sample_name]

        # ==================== EPOCH-LEVEL VIEWS (coupling term) ====================
        # Covariances of X in each epoch, (lag, trial, Nty, Nx, Nx), then pooled over trials
        epochs = self.epoch_mapping(X, Y)
        Cxxe_trials = epoch_covariances(X.data, epochs)
        Cxxe = Cxxe_trials.reshape(N_lags, -1, Nx, Nx)
        Y_epochs = Y.data.reshape(-1, Ny)
        Y_epochs = Y_epochs - Y_epochs.mean(axis=0)
        NE = len(Y_epochs)

        # ==================== TRIAL-LEVEL VIEWS (class terms) ====================
        t = np.asarray(Y[self.sample_name].values, dtype=float)
        in_x = (t >= self.class_window_x[0]) & (t <= self.class_window_x[1])
        in_y = (t >= self.class_window_y[0]) & (t <= self.class_window_y[1])
        if not in_x.any() or not in_y.any():
            raise ValueError(f"Empty class window: x {self.class_window_x}, y {self.class_window_y}, "
                             f"but Y spans [{t[0]}, {t[-1]}].")
        # Mean lag-0 covariance and mean Y in the windows, one per trial
        Cbar = Cxxe_trials[0][:, in_x].mean(axis=1)
        Ybar = Y.data[:, in_y].mean(axis=1)
        Ybar = Ybar - Ybar.mean(axis=0)
        # One label row per trial: the epoch rows are trial-major and constant within a trial
        Zk = Z.reshape(Nk, Nty, Nz)[:, 0]

        # ==================== METRICS ====================
        Cxx = Cxxe.mean(axis=(0, 1))
        Cyy = (Y_epochs.T @ Y_epochs) / NE
        Czz = (Zk.T @ Zk) / Nk

        # L2 penalty, as in dmSPoC (Ledoit-Wolf units default to the trials)
        n_units = self.n_units if self.n_units is not None else Nk
        self.gamma_x = self.gamma_y = 0.0
        if self.l2_reg[0]:
            X_samples = np.moveaxis(X.data, 0, -2).reshape(-1, Nx)
            Cxx, self.gamma_x = shrink_cov(Cxx, self.l2_reg[0], X=X_samples, n_units=n_units)
        if self.l2_reg[1]:
            Cyy, self.gamma_y = shrink_cov(Cyy, self.l2_reg[1], X=Y_epochs, n_units=n_units)

        for C, name in ((Cxx, "X"), (Cyy, "Y")):
            eigvals = np.linalg.eigvalsh(C)
            if eigvals[0] < 1e-10 * eigvals[-1]:
                raise ValueError(f"The covariance of {name} is singular (rank-deficient data), so "
                                 "dmSPoCPlus is not reliable. Use a non-zero l2_reg.")

        # Centered indicators have rank N_classes - 1: that many distinct contrasts
        N_contrasts = Nz - 1
        if self.deflate_z and self.N_components > N_contrasts:
            warnings.warn(f"With deflate_z, only the first {N_contrasts} components have class terms; "
                          "the rest are plain mSPoC components.", stacklevel=4)

        # ==================== COMPONENTS ====================
        Wx = np.zeros([Nx, self.N_components])
        Wy = np.zeros([Ny, self.N_components])
        Wz = np.zeros([Nz, self.N_components])
        Wt = np.zeros([N_lags, self.N_components])
        corrs = np.zeros([3, self.N_components])

        for i in range(self.N_components):
            # Deflate X and Y w.r.t. the filters found so far, and the trial-level views alike
            if i == 0:
                Bx, By = np.eye(Nx), np.eye(Ny)
                Cxxe_i, Y_i, Cxx_i, Cyy_i, Cbar_i, Ybar_i = Cxxe, Y_epochs, Cxx, Cyy, Cbar, Ybar
            else:
                Bx, By, Cxxe_i, Y_i, Cxx_i, Cyy_i = deflate(Wx[:, :i], Wy[:, :i], Cxxe, Y_epochs, Cxx, Cyy,
                                                            rng, self.deflation)
                Cbar_i, Ybar_i = deflate_trial_views(Wx[:, :i], Wy[:, :i], Bx, By, Cbar, Ybar, Cxx, Cyy,
                                                     self.deflation)

            if self.deflate_z and i >= N_contrasts:
                # Label space exhausted: plain mSPoC component
                rho, wx, wy, wt = mSPoC.one_unit_algorithm(self, Cxxe_i, Y_i, Cxx_i, Cyy_i, rng)
                rho, wz = np.array([rho, 0.0, 0.0]), np.zeros(Nz)
            else:
                # Label view: the full class space, or its part uncorrelated with the previous contrasts
                Pz = label_projector(Wz[:, :i], Czz) if self.deflate_z and i > 0 else np.eye(Nz)
                Zk_i = Zk @ Pz
                Czz_i, _ = shrink_cov((Zk_i.T @ Zk_i) / Nk, RIDGE_Z)
                rho, wx, wy, wz, wt = self.one_unit_algorithm(Cxxe_i, Y_i, Cbar_i, Ybar_i, Zk_i,
                                                              Cxx_i, Cyy_i, Czz_i, rng)
                # Back to the original label coordinates: Zk @ (Pz wz) = Zk_i @ wz
                wz = Pz @ wz

            # Project into original space
            Wx[:, i] = Bx @ wx
            Wy[:, i] = By @ wy
            Wz[:, i] = wz
            Wt[:, i] = wt
            corrs[:, i] = rho

        # Order components in descending sign-invariant score, as in dmSPoC
        order = np.argsort(self.weights @ np.abs(corrs))[::-1]
        Wx, Wy, Wz, Wt, corrs = Wx[:, order], Wy[:, order], Wz[:, order], Wt[:, order], corrs[:, order]

        # Y filters back to the original features: Y @ (V wy) = (Y V) @ wy
        if V is not None:
            Wy = V @ Wy

        return Wx, Wy, Wz, Wt, corrs

    def one_unit_algorithm(self, Cxxe, Y, Cbar, Ybar, Zk, Cxx, Cyy, Czz, rng):
        """One set of filters, by alternating single-filter steps (see dmSPoC.one_unit_algorithm).

        Differences with dmSPoC: the class terms use the trial-level views, so

        - wy: c = a1 <Y hphi_x>_epochs + a3 <Ybar sz>_trials, metric Cyy.
        - wz: c = <Zk (a2 phibar + a3 sybar)>_trials, metric Czz (over trials).
        - wx: A = a1 <(wt (x) sy) Cxxe>_epochs + a2 <sz Cbar>_trials, metric Cxx.

        with a1 = w1 / std(hphi_x), a2 = w2 / std(phibar), a3 = w3 / std(sybar), since
        only sy and sz have unit variance through their metrics.

        Args:
            Cxxe (ndarray): Lagged epoch covariances of X, (N_lags, NE, Nx, Nx).
            Y (ndarray): Y at the epochs, centered, (NE, Ny).
            Cbar (ndarray): Window-mean lag-0 covariance per trial, (Nk, Nx, Nx).
            Ybar (ndarray): Window-mean Y per trial, centered, (Nk, Ny).
            Zk (ndarray): Centered (possibly deflated) class indicators per trial, (Nk, Nz).
            Cxx, Cyy, Czz (ndarray): Metrics of the wx, wy, and wz steps.
            rng (Generator): Random generator for the initialization.

        Returns:
            tuple: (rho, wx, wy, wz, wt), with rho the correlations (coupling over
                epochs, x_class and y_class over trials) of the best restart.
        """
        N_lags, Nx = Cxxe.shape[0], Cxxe.shape[-1]
        Ny, Nz, NE, Nk = Y.shape[1], Zk.shape[1], Y.shape[0], Zk.shape[0]
        w1, w2, w3 = self.weights

        # Flattened covariances: each power evaluation is one matrix-vector product
        Cxxe_flat = Cxxe.reshape(-1, Nx * Nx)
        Cbar_flat = Cbar.reshape(Nk, Nx * Nx)

        def embedded_power(wx):
            """Epoch-wise power of wx' X, lagged and centered (N_lags, NE)."""
            Phi_x = (Cxxe_flat @ np.outer(wx, wx).ravel()).reshape(Cxxe.shape[:2])
            Phi_x = Phi_x - Phi_x.mean(axis=1, keepdims=True)
            return Phi_x

        def window_power(wx):
            """Window-mean power of wx' X per trial, centered (Nk,)."""
            phibar = Cbar_flat @ np.outer(wx, wx).ravel()
            phibar = phibar - phibar.mean()
            return phibar

        corr = lambda a, b: np.corrcoef(a, b)[0, 1]
        metric_x, metric_y, metric_z = factorize_metric(Cxx), factorize_metric(Cyy), factorize_metric(Czz)

        score_best = 0.0
        rho_best = wx_best = wy_best = wz_best = wt_best = None
        for _ in range(self.N_restarts):
            # Random, normalized initial filters
            wx = rng.standard_normal(Nx)
            wy = rng.standard_normal(Ny)
            wz = rng.standard_normal(Nz)
            wt = rng.standard_normal(N_lags)
            wy = wy / np.sqrt(wy @ Cyy @ wy)
            wz = wz / np.sqrt(wz @ Czz @ wz)
            wt = wt / np.linalg.norm(wt)
            Phi_x, phibar = embedded_power(wx), window_power(wx)

            converged = False
            rho_old = np.full(3, np.inf)
            for _ in range(self.max_iter):
                # Term weights from the current scales, frozen for this sweep
                a1 = w1 / (np.std(wt @ Phi_x) + EPS)
                a2 = w2 / (np.std(phibar) + EPS)
                a3 = w3 / (np.std(Ybar @ wy) + EPS)

                # Temporal filter wt (unit norm), as in mSPoC
                sy = Y @ wy
                wt = solve_filter(c=Phi_x @ sy / NE)

                # Spatial filter wy: coupling target over epochs + class target over trials
                cy = a1 * Y.T @ (wt @ Phi_x) / NE + a3 * Ybar.T @ (Zk @ wz) / Nk
                wy = solve_filter(c=cy, kappa=self.l1_reg[1], w_init=wy, metric=metric_y)
                sy, sybar = Y @ wy, Ybar @ wy

                # Class filter wz (kept as is when the class terms are off)
                cz = Zk.T @ (a2 * phibar + a3 * sybar) / Nk
                if np.abs(cz).max() > EPS:
                    wz = solve_filter(c=cz, metric=metric_z)
                sz = Zk @ wz

                # Spatial filter wx: coupling over lagged epochs + CSP-like class term over trials
                Ax = (np.tensordot(a1 * np.outer(wt, sy), Cxxe, axes=2) / NE
                      + np.tensordot(a2 * sz, Cbar, axes=1) / Nk)
                wx = solve_filter(A=Ax, kappa=self.l1_reg[0], select="abs", metric=metric_x)
                Phi_x, phibar = embedded_power(wx), window_power(wx)

                rho = np.array([corr(wt @ Phi_x, sy), corr(phibar, sz), corr(sybar, sz)])
                # Convergence on magnitudes, since the signs are a gauge
                if np.max(np.abs(np.abs(rho) - np.abs(rho_old))) < self.tol:
                    converged = True
                    break
                rho_old = rho

            score = self.weights @ np.abs(rho)
            if converged and score > score_best:
                score_best = score
                rho_best, wx_best, wy_best, wz_best, wt_best = rho, wx, wy, wz, wt

        if wx_best is None:
            warnings.warn(f"dmSPoCPlus did not converge in any of the {self.N_restarts} restarts "
                          "(reached maximum number of iterations). Returning last computed filters.",
                          stacklevel=4)
            rho_best, wx_best, wy_best, wz_best, wt_best = rho, wx, wy, wz, wt

        return rho_best, wx_best, wy_best, wz_best, wt_best


# ==================== HELPERS ====================

def pca_basis(Y, n):
    """Top n principal axes of the samples Y (N, Ny), as the columns of an (Ny, n) matrix."""
    if not 0 < n <= min(Y.shape):
        raise ValueError(f"n_pca_y must be in [1, {min(Y.shape)}], but got {n}.")
    _, _, Vt = np.linalg.svd(Y - Y.mean(axis=0), full_matrices=False)
    V = Vt[:n].T
    return V

def deflate_trial_views(Wx, Wy, Bx, By, Cbar, Ybar, Cxx, Cyy, method):
    """Apply to the trial-level views the same deflation mspoc.deflate applied to Cxxe and Y.

    Both methods are now one basis per modality (see utils.deflation_basis), so the Bx, By
    that deflate returned are reused as they are: Wx, Wy, Cxx, Cyy and method are no longer
    needed and are kept only so that callers passing them positionally keep working.
    """
    return Bx.T @ Cbar @ Bx, Ybar @ By

def label_projector(Wz, Czz):
    """Projector Pz such that the scores of Zk @ Pz are uncorrelated (over trials) with Zk @ Wz.

    Pz = I - Wz (Wz' Czz Wz)^-1 Wz' Czz, so that Wz' Czz Pz = 0. A filter wz found on the
    deflated view Zk @ Pz is Pz @ wz in the original label coordinates.
    """
    Pz = np.eye(len(Wz)) - Wz @ np.linalg.solve(Wz.T @ Czz @ Wz, Wz.T @ Czz)
    return Pz
