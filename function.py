import numpy as np


def l2_normalize_rows(X, eps=1e-12):
    X = np.asarray(X, dtype=np.float32)
    row_norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (row_norms + eps)


def logsumexp(A, axis=-1):
    A = np.asarray(A, dtype=np.float32)
    max_vals = np.max(A, axis=axis, keepdims=True)
    shifted = A - max_vals
    sum_exp = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    out = max_vals + np.log(sum_exp)
    return out.squeeze(axis)


def typical_scale(X, seed=0, num_pairs=4000):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float32)

    n = X.shape[0]
    i = rng.integers(0, n, size=num_pairs)
    j = rng.integers(0, n, size=num_pairs)

    diffs = X[i] - X[j]
    distances = np.linalg.norm(diffs, axis=1)
    return float(np.median(distances))


def farthest_point_sampling(X, L, seed=0):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float32)

    n = X.shape[0]
    if L < 1 or L > n:
        raise ValueError("L must be between 1 and the number of points")

    chosen = np.empty(L, dtype=np.int64)
    chosen[0] = rng.integers(0, n)

    first_center = X[chosen[0]]
    min_dist_sq = np.sum((X - first_center) ** 2, axis=1)

    for t in range(1, L):
        chosen[t] = int(np.argmax(min_dist_sq))
        new_center = X[chosen[t]]
        new_dist_sq = np.sum((X - new_center) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)

    return chosen


class MysteriousObjective:
    def __init__(
        self,
        centers,
        amps,
        sigmas,
        mode="softmax",
        tau=15.0,
        noise_std=0.02,
        seed=0,
        normalize_inputs=False,
    ):
        centers = np.asarray(centers, dtype=np.float32)
        amps = np.asarray(amps, dtype=np.float32).reshape(-1)
        sigmas = np.asarray(sigmas, dtype=np.float32).reshape(-1)

        if centers.ndim != 2:
            raise ValueError("centers must have shape (L, d)")

        L = centers.shape[0]
        if amps.shape[0] != L or sigmas.shape[0] != L:
            raise ValueError("amps and sigmas must have length L")

        mode = mode.lower().strip()
        if mode not in ["max", "softmax"]:
            raise ValueError("mode must be 'max' or 'softmax'")

        if tau <= 0:
            raise ValueError("tau must be positive")
        if noise_std < 0:
            raise ValueError("noise_std must be nonnegative")

        self.centers = centers
        self.amps = amps
        self.sigmas = np.maximum(sigmas, 1e-6)
        self.mode = mode
        self.tau = float(tau)
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self.normalize_inputs = bool(normalize_inputs)

        self.rng = np.random.default_rng(self.seed)

    def __call__(self, x, noisy=True):
        return self.f(x, noisy)

    def f(self, x, noisy=True):
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)

        if self.normalize_inputs:
            x = l2_normalize_rows(x)

        diff = x - self.centers
        dist_sq = np.sum(diff ** 2, axis=1)

        values = self.amps * np.exp(-dist_sq / (2.0 * (self.sigmas ** 2)))

        if self.mode == "max":
            y = float(np.max(values))
        else:
            y = float(logsumexp(self.tau * values, axis=0) / self.tau)

        if noisy and self.noise_std > 0:
            y = y + float(self.noise_std * self.rng.standard_normal())

        return y

    def eval_pool(self, X, noisy=True, seed=None):
        X = np.asarray(X, dtype=np.float32)

        if self.normalize_inputs:
            X = l2_normalize_rows(X)

        diff = X[:, None, :] - self.centers[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=2)

        G = self.amps[None, :] * np.exp(
            -dist_sq / (2.0 * (self.sigmas[None, :] ** 2))
        )

        if self.mode == "max":
            y = np.max(G, axis=1)
        else:
            y = logsumexp(self.tau * G, axis=1) / self.tau

        if noisy and self.noise_std > 0:
            if seed is None:
                rng = np.random.default_rng(self.seed)
            else:
                rng = np.random.default_rng(seed)
            noise = self.noise_std * rng.standard_normal(size=y.shape)
            y = y + noise

        return y.astype(np.float32)


def make_objective_from_pool(
    X_pool,
    L=8,
    seed=0,
    mode="softmax",
    tau=15.0,
    noise_std=0.02,
    normalize_inputs=True,
    sigma_mult=0.20,
    amp_range=(0.8, 1.2),
):
    X = np.asarray(X_pool, dtype=np.float32)

    if normalize_inputs:
        X = l2_normalize_rows(X)

    center_indices = farthest_point_sampling(X, L=L, seed=seed)
    centers = X[center_indices]

    rng = np.random.default_rng(seed + 12345)
    amps = rng.uniform(amp_range[0], amp_range[1], size=L).astype(np.float32)

    scale = typical_scale(X, seed=seed + 54321)
    sigmas = (sigma_mult * scale) * np.ones(L, dtype=np.float32)

    obj = MysteriousObjective(
        centers=centers,
        amps=amps,
        sigmas=sigmas,
        mode=mode,
        tau=tau,
        noise_std=noise_std,
        seed=seed,
        normalize_inputs=normalize_inputs,
    )

    return obj, center_indices