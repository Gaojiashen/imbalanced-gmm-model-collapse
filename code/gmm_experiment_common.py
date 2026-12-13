"""Shared GMM training and reproducibility primitives.

The class-wise study evaluates population densities separately; training and
historical seed streams are unchanged. Importing performs no training or writes.
"""
from __future__ import annotations
import csv
import hashlib
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
INITIAL = ROOT / "outputs/datas/initial_samples_n2000_seed42.npz"
FIRST_MODEL = ROOT / "outputs/models/generation1_fit42_sample43_k5_model.json"
TRUE_CONFIG = ROOT / "settings/gao_unbalanced_true_gmm.json"
N = N_SAMPLES = 2000
FIT = dict(n_components=25, covariance_type="full", n_init=3, init_params="kmeans",
           max_iter=300, tol=1e-4, reg_covar=1e-6)


def load_gmm(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load weights, means and full covariance matrices without altering them."""
    raw = path.read_bytes()
    config = json.loads(raw.decode("utf-8-sig"))
    weights = np.asarray(config["weights"], dtype=np.float64)
    means = np.asarray(config["means"], dtype=np.float64)
    covariances = np.asarray(config["covariances"], dtype=np.float64)
    k = config["n_components"]
    d = config["dimension"]
    if d != 2:
        raise ValueError("The scatter plot requires a two-dimensional GMM.")
    if weights.shape != (k,) or means.shape != (k, d):
        raise ValueError("Weights or means do not match the declared GMM dimensions.")
    if covariances.shape != (k, d, d):
        raise ValueError("Covariances do not match the declared GMM dimensions.")
    if not all(np.isfinite(a).all() for a in (weights, means, covariances)):
        raise ValueError("GMM parameters must be finite.")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("Weights must be nonnegative and sum to one.")
    if not np.allclose(covariances, covariances.swapaxes(1, 2), rtol=0, atol=1e-12):
        raise ValueError("Covariance matrices must be symmetric.")
    if np.any(np.linalg.eigvalsh(covariances) <= 0):
        raise ValueError("Covariance matrices must be positive definite.")
    return weights, means, covariances, hashlib.sha256(raw).hexdigest()


def sample_gmm(
    weights: np.ndarray, means: np.ndarray, covariances: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Choose each component independently, then sample its Gaussian.

    Component counts are random; expected counts are not imposed as quotas.
    Preserve the original sampled order rather than sorting by component.
    """
    rng = np.random.default_rng(seed)
    component_ids = rng.choice(len(weights), size=N_SAMPLES, p=weights)
    samples = np.empty((N_SAMPLES, means.shape[1]), dtype=np.float64)
    for component_id in range(len(weights)):
        mask = component_ids == component_id
        samples[mask] = rng.multivariate_normal(
            means[component_id], covariances[component_id], size=int(mask.sum()),
            check_valid="raise",
        )
    return samples, component_ids


def save_scatter(samples: np.ndarray, means: np.ndarray, seed: int, path: Path) -> None:
    """Plot all observations on equal spatial scales, with true centers marked."""
    with plt.rc_context({"font.size": 11, "axes.titlesize": 14}):
        fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
        ax.scatter(
            samples[:, 0], samples[:, 1], s=9, alpha=0.6,
            color="#0072B2", edgecolors="none", label="Initial samples", zorder=2,
        )
        ax.scatter(
            means[:, 0], means[:, 1], s=35, marker="x", linewidths=1.2,
            color="#222222", label="True component centers", zorder=3,
        )
        ax.set_title(f"Unbalanced GMM: {len(samples):,} initial samples\nSeed = {seed}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2, frameon=False)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_input(path: Path) -> np.ndarray:
    """Only coordinates are used for unsupervised training."""
    with np.load(path, allow_pickle=False) as archive:
        x = np.asarray(archive["X"], dtype=np.float64)
    if x.shape != (N_SAMPLES, 2) or not np.isfinite(x).all():
        raise ValueError("Input X must contain exactly 2,000 finite two-dimensional points.")
    return x


def assign_classes(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Use a fixed common partition; never interpret fitted component IDs as classes."""
    return cdist(x, centers, metric="sqeuclidean").argmin(axis=1)


def create_cpu_model(seed, n_components=25):
    """Use the same EM settings for the first fit and recursive CPU fits."""
    return GaussianMixture(**{**FIT, "n_components": n_components}, random_state=seed)


def fit_cuda(x, seed, args):
    """Fit full-covariance 2D GMM using three GPU-batched EM starts.

    CPU k-means uses the same n_init=1 and advancing RandomState as sklearn's
    GaussianMixture. EM follows E/M updates and lower-bound convergence; all
    parameters are relearned every generation, with no warm start or true labels.
    """
    import torch

    settings = FIT
    starts, components = settings["n_init"], settings["n_components"]
    rng = np.random.RandomState(seed)
    labels = np.stack([KMeans(n_clusters=components, n_init=1, random_state=rng).fit(x).labels_
                       for _ in range(starts)])
    with torch.no_grad():
        data = torch.as_tensor(x, dtype=torch.float64, device="cuda")
        responsibilities = torch.nn.functional.one_hot(
            torch.as_tensor(labels, dtype=torch.int64, device="cuda"), num_classes=components
        ).to(torch.float64)
        identity = torch.eye(2, dtype=data.dtype, device=data.device)

        def maximize(resp):
            counts = resp.sum(dim=1) + 10 * torch.finfo(data.dtype).eps
            weights = counts / counts.sum(dim=1, keepdim=True)
            means = torch.einsum("rnk,nd->rkd", resp, data) / counts[..., None]
            diff = data[None, :, None, :] - means[:, None, :, :]
            cov = torch.einsum("rnk,rnki,rnkj->rkij", resp, diff, diff) / counts[..., None, None]
            return weights, means, cov + settings["reg_covar"] * identity

        def log_density(weights, means, cov):
            # Explicit 2x2 solve avoids launching many small matrix solvers.
            diff = data[None, :, None, :] - means[:, None, :, :]
            a, b, c = cov[..., 0, 0][:, None], cov[..., 0, 1][:, None], cov[..., 1, 1][:, None]
            determinant = a * c - b.square()
            dx, dy = diff[..., 0], diff[..., 1]
            quadratic = (c * dx.square() - 2 * b * dx * dy + a * dy.square()) / determinant
            return weights[:, None].log() - np.log(2 * np.pi) - 0.5 * (determinant.log() + quadratic)

        weights, means, cov = maximize(responsibilities)
        previous = torch.full((starts,), -torch.inf, dtype=data.dtype, device=data.device)
        converged = torch.zeros(starts, dtype=torch.bool, device=data.device)
        iterations = torch.full((starts,), settings["max_iter"], dtype=torch.int64, device=data.device)
        for iteration in range(1, settings["max_iter"] + 1):
            densities = log_density(weights, means, cov)
            normalizer = densities.logsumexp(dim=-1)
            lower_bound = normalizer.mean(dim=1)
            updated = maximize((densities - normalizer[..., None]).exp())
            active = ~converged
            weights = torch.where(active[:, None], updated[0], weights)
            means = torch.where(active[:, None, None], updated[1], means)
            cov = torch.where(active[:, None, None, None], updated[2], cov)
            newly_converged = active & ((lower_bound - previous).abs() < settings["tol"])
            iterations = torch.where(newly_converged, iteration, iterations)
            converged |= newly_converged
            previous = lower_bound
            if bool(converged.all()):
                break
        likelihood = log_density(weights, means, cov).logsumexp(dim=-1).mean(dim=1)
        best = int(likelihood.argmax().item())
        if not bool(torch.isfinite(likelihood).all()):
            raise FloatingPointError("Nonfinite CUDA EM likelihood.")
        p = {"weights": weights[best].cpu().numpy(), "means": means[best].cpu().numpy(),
             "covariances": cov[best].cpu().numpy()}
        training = {"converged": bool(converged[best].item()), "n_iter": int(iterations[best].item()),
                    "mean_train_log_likelihood": float(likelihood[best].item())}
        return p, training


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parameters(saved):
    return {key: np.asarray(saved[key], dtype=np.float64)
            for key in ("weights", "means", "covariances")}


def random_stream(seed, generation, purpose):
    # purpose: 0=training sample, 1=EM initialization, 2=evaluation sample.
    return np.random.default_rng(np.random.SeedSequence([seed, generation, purpose]))


def sample(p, rng, size=N, covariance_scale=1.0):
    labels = rng.choice(len(p["weights"]), size=size, p=p["weights"])
    factors = np.linalg.cholesky(p["covariances"])
    if covariance_scale != 1.0:
        factors = factors * np.sqrt(covariance_scale)
    x = p["means"][labels] + np.einsum(
        "nij,nj->ni", factors[labels], rng.standard_normal((size, 2)))
    return x, labels


def fit_cpu(x, seed, args):
    model = create_cpu_model(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x)
    return ({"weights": model.weights_, "means": model.means_, "covariances": model.covariances_},
            {"converged": bool(model.converged_), "n_iter": int(model.n_iter_),
             "mean_train_log_likelihood": float(model.score(x))})


def save_checkpoint(directory, generation, p, training):
    payload = {key: value.tolist() for key, value in p.items()}
    payload.update(generation=generation, training=training)
    write_json(directory / f"generation_{generation:04d}.json", payload)
    # Replace only after the complete new checkpoint has been written.
    temporary = directory / "latest.tmp"
    write_json(temporary, payload)
    temporary.replace(directory / "latest.json")


def match_effective_size(sizes, errors, target):
    """Unique local interpolation in log(sample size); never extrapolate.

    Nonmonotone calibration can give several crossings: return ambiguous
    rather than imposing a decreasing curve that the observations do not show.
    """
    sizes, errors = np.asarray(sizes, float), np.asarray(errors, float)
    candidates = [float(n) for n, error in zip(sizes, errors) if np.isclose(error, target, rtol=1e-10, atol=1e-12)]
    for a, b, ea, eb in zip(sizes[:-1], sizes[1:], errors[:-1], errors[1:]):
        if min(ea, eb) < target < max(ea, eb):
            fraction = (target - ea) / (eb - ea)
            candidates.append(float(np.exp(np.log(a) + fraction * np.log(b / a))))
    candidates = np.unique(np.round(candidates, 8)).tolist()
    if len(candidates) == 1:
        return {"n_effective": candidates[0], "status": "interpolated", "candidates": candidates}
    if candidates:
        return {"n_effective": None, "status": "ambiguous", "candidates": candidates}
    return {"n_effective": None, "status": "outside_calibration_range", "candidates": []}
