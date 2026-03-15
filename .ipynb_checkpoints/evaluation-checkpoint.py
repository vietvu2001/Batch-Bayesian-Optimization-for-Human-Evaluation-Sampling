import numpy as np
import matplotlib.pyplot as plt


def to_numpy(x):
    try:
        return x.detach().cpu().numpy()
    except AttributeError:
        return np.asarray(x)


def best_so_far_min_regret_from_history(
    history,
    y_latent,
    f_star=None,
    init_idx=None,
    T=None,
):
    T_run = len(history)

    if T_run == 0:
        if T is None:
            return np.array([], dtype=float)
        else:
            return np.full(T, np.nan, dtype=float)

    y_np = to_numpy(y_latent)

    if f_star is None:
        f_star = float(np.max(y_np))

    running_best = -np.inf

    if init_idx is not None:
        init_idx = np.asarray(list(init_idx), dtype=int)
        if len(init_idx) > 0:
            running_best = float(np.max(y_np[init_idx]))

    rmin = np.empty(T_run, dtype=float)

    for t in range(T_run):
        h = history[t]
        idx = np.asarray(h["selected_idx"], dtype=int)

        if len(idx) > 0:
            batch_best = float(np.max(y_np[idx]))
            running_best = max(running_best, batch_best)

        rmin[t] = f_star - running_best

    if T is not None and T > T_run:
        rmin = np.pad(rmin, (0, T - T_run), mode="edge")

    return rmin


def mean_cum_regret_from_history(
    history,
    y_latent,
    f_star=None,
    m=None,
    init_evals=0,
    T=None,
):
    T_run = len(history)

    if T_run == 0:
        if T is None:
            return np.array([], dtype=float)
        else:
            return np.full(T, np.nan, dtype=float)

    y_np = to_numpy(y_latent)

    if f_star is None:
        f_star = float(np.max(y_np))

    if m is None:
        m = len(history[0]["selected_idx"])

    inst_regret_sum = np.zeros(T_run, dtype=float)

    for t in range(T_run):
        h = history[t]
        idx = np.asarray(h["selected_idx"], dtype=int)
        vals = y_np[idx]
        inst_regret_sum[t] = float(np.sum(f_star - vals))

    cum_regret = np.cumsum(inst_regret_sum)
    denom = init_evals + (np.arange(T_run) + 1) * int(m)
    mean_cum = cum_regret / denom

    if T is not None and T > T_run:
        mean_cum = np.pad(mean_cum, (0, T - T_run), mode="edge")

    return mean_cum


def batch_simple_regret_from_history(
    history,
    y_latent,
    f_star=None,
    reduce="max",
    T=None,
):
    T_run = len(history)

    if T_run == 0:
        if T is None:
            return np.array([], dtype=float)
        else:
            return np.full(T, np.nan, dtype=float)

    y_np = to_numpy(y_latent)

    if f_star is None:
        f_star = float(np.max(y_np))

    reduce = reduce.lower()
    if reduce != "max" and reduce != "mean":
        raise ValueError("reduce must be 'max' or 'mean'")

    r_batch = np.empty(T_run, dtype=float)

    for t in range(T_run):
        h = history[t]
        idx = np.asarray(h["selected_idx"], dtype=int)

        if len(idx) == 0:
            r_batch[t] = np.nan
            continue

        vals = y_np[idx]

        if reduce == "max":
            batch_value = float(np.max(vals))
        else:
            batch_value = float(np.mean(vals))

        r_batch[t] = f_star - batch_value

    if T is not None and T > T_run:
        r_batch = np.pad(r_batch, (0, T - T_run), mode="edge")

    return r_batch


def plot_mean_with_bands(rmins, x=None, band="ci95", label="min", alpha=0.2):
    R = np.asarray(rmins, dtype=float)
    K, T = R.shape

    if x is None:
        x = np.arange(T)

    mean = np.mean(R, axis=0)

    if band == "ci95":
        sd = np.std(R, axis=0, ddof=1)
        se = sd / np.sqrt(K)
        lo = mean - 1.96 * se
        hi = mean + 1.96 * se

    elif band == "iqr":
        lo = np.quantile(R, 0.25, axis=0)
        hi = np.quantile(R, 0.75, axis=0)

    elif isinstance(band, tuple) and len(band) == 3 and band[0] == "quantile":
        qlo = band[1]
        qhi = band[2]
        lo = np.quantile(R, qlo, axis=0)
        hi = np.quantile(R, qhi, axis=0)

    else:
        raise ValueError("band must be 'ci95', 'iqr', or ('quantile', lo, hi)")

    plt.plot(x, mean, label=label)
    plt.fill_between(x, lo, hi, alpha=alpha)
    plt.xlabel("iteration")
    plt.ylabel("value")
    plt.legend()