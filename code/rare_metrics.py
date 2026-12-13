"""Population metrics on fixed Voronoi regions of the true rectangular grid.

Mass is integrated analytically up to deterministic Gauss-Legendre quadrature
of the bivariate Gaussian CDF. Overlap uses independent stratified Sobol
points from p(x | region), not samples from the fitted GMM. No k-NN metric,
undefined small-class convention, or fitted-component label matching.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from scipy.stats import qmc
from numpy.polynomial.legendre import leggauss

import gmm_experiment_common as core


def log_density(p, x):
    """Evaluate the complete mixture, in log space, at a batch of 2D points."""
    means, cov, w = p["means"], p["covariances"], p["weights"]
    dx = x[:, 0, None] - means[None, :, 0]
    dy = x[:, 1, None] - means[None, :, 1]
    # Cholesky solve avoids cancellation for nearly singular correlations.
    L = np.linalg.cholesky(cov)
    zx = dx / L[:, 0, 0]
    zy = (dy - L[:, 1, 0] * zx) / L[:, 1, 1]
    with np.errstate(divide="ignore"):
        log_w = np.log(w)
    normalizer = log_w - np.log(2*np.pi) - np.log(L[:, 0, 0]) - np.log(L[:, 1, 1])
    return logsumexp(normalizer - 0.5*(zx*zx + zy*zy), axis=1)


class RegionEvaluator:
    """Known Cartesian-grid regions, independent of any fitted component IDs."""
    def __init__(self, config=None, overlap_power=11, seed=183047, quadrature=80):
        config = config or core.read_json(core.TRUE_CONFIG)
        self.true = core.parameters(config)
        self.centers = self.true["means"]
        self.rare = np.isin(np.arange(len(self.centers)), config["rare_component_indices_zero_based"])
        self.axes = [np.unique(self.centers[:, d]) for d in (0, 1)]
        if len(self.centers) != len(self.axes[0])*len(self.axes[1]):
            raise ValueError("The target must be a full Cartesian grid.")
        self.edges = [np.r_[-np.inf, (a[1:]+a[:-1])/2, np.inf] for a in self.axes]
        self.ix = np.searchsorted(self.axes[0], self.centers[:, 0])
        self.iy = np.searchsorted(self.axes[1], self.centers[:, 1])
        self.nodes, self.weights = leggauss(quadrature)
        self.true_mass = self.region_mass(self.true)
        # Target covariances are diagonal. Draw independently from each
        # exact conditional region distribution via mixture + truncated normals.
        cov = self.true["covariances"]
        if not np.allclose(cov[:, 0, 1], 0):
            raise ValueError("Conditional reference sampling assumes diagonal true covariance.")
        mu, sd = self.centers, np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        all_points = []
        for k, (i, j) in enumerate(zip(self.ix, self.iy)):
            lo = np.array([self.edges[0][i], self.edges[1][j]])
            hi = np.array([self.edges[0][i+1], self.edges[1][j+1]])
            low = ndtr((lo-mu)/sd)
            high = ndtr((hi-mu)/sd)
            prob = self.true["weights"] * np.prod(high-low, axis=1)
            prob /= prob.sum()
            u = qmc.Sobol(3, scramble=True, seed=seed+k).random_base2(overlap_power)
            cdf = np.cumsum(prob)
            cdf[-1] = 1.
            ids = np.searchsorted(cdf, u[:, 0], side="right")
            quant = low[ids] + (high[ids]-low[ids])*u[:, 1:]
            quant = np.clip(quant, np.nextafter(0., 1.), np.nextafter(1., 0.))
            all_points.append(mu[ids]+sd[ids]*ndtri(quant))
        self.points = np.concatenate(all_points)
        self.log_true = log_density(self.true, self.points)
        self.n_per_region = 2**overlap_power

    def region_mass(self, p):
        """Integrate a full-covariance 2D mixture over all rectangular regions.

        Plackett identity with correlation r=sin(theta) removes the
        1/sqrt(1-r^2) singularity from the correlation integral.
        Infinite boundary CDFs use exact univariate limits.
        """
        cov = p["covariances"]
        std = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        h = (self.edges[0][None, 1:-1]-p["means"][:, 0, None])/std[:, 0, None]
        k = (self.edges[1][None, 1:-1]-p["means"][:, 1, None])/std[:, 1, None]
        rho = np.clip(cov[:, 0, 1]/(std[:, 0]*std[:, 1]), -1+1e-15, 1-1e-15)
        theta = np.arcsin(rho)[:, None, None, None]
        t = theta * (self.nodes[None, None, None, :]+1)/2
        r = np.sin(t)
        h4, k4 = h[:, :, None, None], k[:, None, :, None]
        exponent = -0.5*((h4-r*k4)**2/np.cos(t)**2+k4*k4)
        correction = (theta[..., 0]/(4*np.pi)) * np.sum(self.weights*np.exp(exponent), axis=-1)
        cdf = np.zeros((len(cov), len(self.edges[0]), len(self.edges[1])))
        cdf[:, 1:-1, 1:-1] = ndtr(h)[:, :, None]*ndtr(k)[:, None, :]+correction
        cdf[:, 1:-1, -1] = ndtr(h)
        cdf[:, -1, 1:-1] = ndtr(k)
        cdf[:, -1, -1] = 1.
        cells = np.diff(np.diff(cdf, axis=1), axis=2)[:, self.ix, self.iy]
        # Roundoff/finite quadrature can cause tiny negative rectangle masses.
        if cells.min() < -1e-5:
            raise FloatingPointError(f"Region integration failed: min mass {cells.min()}")
        cells = np.maximum(cells, 0.)
        cells /= cells.sum(axis=1, keepdims=True)
        return p["weights"] @ cells

    def evaluate(self, p):
        mass = self.region_mass(p)
        rho = mass/self.true_mass
        # min(1, sum(r_i)) = min(1, sum(min(1,r_i))); each term is
        # nonnegative. Evaluate in component-sized buffers to reduce memory
        # traffic; clipping before exponentiation is stable for tiny peaks.
        L = np.linalg.cholesky(p["covariances"])
        with np.errstate(divide="ignore"):
            coef = np.log(p["weights"])-np.log(2*np.pi)-np.log(L[:,0,0])-np.log(L[:,1,1])
        ratio=np.zeros(len(self.points))
        x,y=self.points.T
        for i in range(len(coef)):
            zx=(x-p["means"][i,0])/L[i,0,0]
            zy=(y-p["means"][i,1]-L[i,1,0]*zx)/L[i,1,1]
            ratio+=np.exp(np.minimum(coef[i]-self.log_true-.5*(zx*zx+zy*zy),0))
        overlap_raw=np.minimum(ratio,1).reshape(len(mass),-1).mean(axis=1)
        # Enforce exact population bounds despite finite QMC integration noise.
        overlap = np.clip(np.minimum(overlap_raw, rho), 0., 1.)
        metrics = {
            "mass": mass, "mass_ratio": rho, "mass_error": np.abs(rho-1),
            "density_overlap": overlap,
            "density_error": np.maximum(1+rho-2*overlap, 0.),
            "covered": (rho>=0.1).astype(float),
        }
        groups = {}
        for group, mask in (("rare", self.rare), ("common", ~self.rare)):
            groups[group] = {key: float(val[mask].mean()) for key, val in metrics.items()}
            groups[group]["mass"] = float(mass[mask].sum())
        # Global L1 error, overlap and mass error are truth-mass-weighted.
        groups["overall"] = {key: float(self.true_mass @ val) for key, val in metrics.items()}
        groups["overall"]["mass"] = float(mass.sum())
        groups["overall"]["covered"] = float(metrics["covered"].mean())
        return {"groups": groups, "classes": {key: val.tolist() for key, val in metrics.items()},
                "overlap_bound_adjustment_max": float(np.max(np.abs(overlap_raw-overlap)))}
