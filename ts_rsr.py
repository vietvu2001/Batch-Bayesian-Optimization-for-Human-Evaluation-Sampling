import torch
from bo_init import refit_with_more_data


@torch.no_grad()
def make_ts_sampler(mu, K_lazy, jitter=1e-8):
    device = mu.device
    dtype = mu.dtype

    try:
        root_decomp = K_lazy.root_decomposition()
        root = root_decomp.root.to_dense()
    except Exception:
        K = K_lazy.to_dense()
        eye = torch.eye(K.shape[0], device=device, dtype=dtype)
        K = K + jitter * eye
        root = torch.linalg.cholesky(K)

    r = root.shape[1]

    def ts_sample(generator=None):
        z = torch.randn(r, device=device, dtype=dtype, generator=generator)
        return mu + root @ z

    return ts_sample


@torch.no_grad()
def greedy_ts_rsr_lazy(
    mu,
    K_lazy,
    diagK,
    m,
    avail_mask,
    noise_var=1.0,
    jitter=1e-10,
    fstar_over_all=False,
    resample_fstar=True,
    guard_margin=0.0,
    max_resamples=200,
    ts_generator=None,
):
    device = mu.device
    dtype = mu.dtype

    selected = []
    M_inv = None

    ts_sample = make_ts_sampler(mu, K_lazy, max(1e-8, jitter))

    psi_each_step = []
    fstar_each_step = []

    for k in range(m):
        candidates = torch.where(avail_mask)[0]
        if candidates.numel() == 0:
            raise RuntimeError("No available candidates left.")

        mu_max = mu[candidates].max()
        target = mu_max + float(guard_margin)

        last = None

        if not resample_fstar:
            f_sample = ts_sample(ts_generator)
            if fstar_over_all:
                fstar_hat = f_sample.max()
            else:
                fstar_hat = f_sample[candidates].max()
        else:
            ok = False
            for _ in range(int(max_resamples)):
                f_sample = ts_sample(ts_generator)
                if fstar_over_all:
                    last = f_sample.max()
                else:
                    last = f_sample[candidates].max()

                if last >= target:
                    ok = True
                    break

            if ok:
                fstar_hat = last
            else:
                fstar_hat = torch.maximum(last, target)

        fstar_each_step.append(float(fstar_hat.item()))

        if k == 0:
            var_cond = diagK[candidates].clamp_min(jitter)
        else:
            S = torch.tensor(selected, device=device, dtype=torch.long)

            block = K_lazy[S][:, candidates].to_dense()
            u = block / noise_var
            tmp = M_inv @ u
            quad = noise_var * (u * tmp).sum(dim=0)

            var_cond = diagK[candidates] - quad
            var_cond = var_cond.clamp_min(jitter)

        sigma_cond = var_cond.sqrt()
        psi = (fstar_hat - mu[candidates]) / sigma_cond

        best_pos = torch.argmin(psi)
        best_idx = candidates[best_pos]

        selected.append(int(best_idx))
        avail_mask[best_idx] = False
        psi_each_step.append(float(psi[best_pos].item()))

        if k == 0:
            s_best = 1.0 + diagK[best_idx] / noise_var
            s_best = s_best.clamp_min(jitter)
            M_inv = torch.ones((1, 1), device=device, dtype=dtype) / s_best
        else:
            old_selected = torch.tensor(selected[:-1], device=device, dtype=torch.long)

            c = K_lazy[old_selected, best_idx].to_dense().reshape(-1)
            c = c / noise_var

            tmpv = M_inv @ c

            schur = 1.0 + diagK[best_idx] / noise_var - (c @ tmpv)
            schur = schur.clamp_min(jitter)

            old_size = M_inv.shape[0]
            M_new = torch.empty((old_size + 1, old_size + 1), device=device, dtype=dtype)

            M_new[:old_size, :old_size] = M_inv + torch.outer(tmpv, tmpv) / schur
            M_new[:old_size, old_size] = -tmpv / schur
            M_new[old_size, :old_size] = -tmpv / schur
            M_new[old_size, old_size] = 1.0 / schur

            M_inv = M_new

    stats = {
        "psi_each_step": psi_each_step,
        "psi_last": float(psi_each_step[-1]) if len(psi_each_step) > 0 else float("nan"),
        "fstar_each_step": fstar_each_step,
        "fstar_last": float(fstar_each_step[-1]) if len(fstar_each_step) > 0 else float("nan"),
    }

    return selected, stats


@torch.no_grad()
def select_batch_ts_rsr_greedy(
    model,
    X_pool,
    m=5,
    noise_var=1.0,
    exclude_mask=None,
    jitter=1e-10,
    fstar_over_all=False,
    resample_fstar=True,
    guard_margin=0.0,
    max_resamples=200,
    ts_generator=None,
):
    post = model.posterior(X_pool)
    mu = post.mean.squeeze(-1)
    K_lazy = post.mvn.lazy_covariance_matrix
    diagK = K_lazy.diagonal()

    N = mu.numel()
    avail = torch.ones(N, device=X_pool.device, dtype=torch.bool)
    if exclude_mask is not None:
        avail = avail & (~exclude_mask)

    selected, stats = greedy_ts_rsr_lazy(
        mu,
        K_lazy,
        diagK,
        m,
        avail.clone(),
        noise_var,
        jitter,
        fstar_over_all,
        resample_fstar,
        guard_margin,
        max_resamples,
        ts_generator,
    )

    del post, K_lazy, diagK, mu
    if X_pool.is_cuda:
        torch.cuda.empty_cache()

    return selected, stats


@torch.no_grad()
def propose_batch_ts_rsr(
    model,
    X_pool,
    used_mask,
    m=5,
    noise_var=1.0,
    fstar_over_all=False,
    resample_fstar=True,
    guard_margin=0.0,
    max_resamples=200,
    ts_generator=None,
):
    selected, stats = select_batch_ts_rsr_greedy(
        model,
        X_pool,
        m,
        noise_var,
        used_mask,
        1e-10,
        fstar_over_all,
        resample_fstar,
        guard_margin,
        max_resamples,
        ts_generator,
    )

    selected = torch.tensor(selected, device=X_pool.device, dtype=torch.long)
    return selected, stats


def run_pool_bo_loop_ts_rsr(
    model,
    X_pool,
    y_latent,
    train_X,
    train_Y,
    init_used_idx,
    T=50,
    m=5,
    obs_noise_std=1.0,
    seed=0,
    do_diagnostics=False,
    diagnostics_every=1,
    diag_jitter=1e-12,
    allow_repeats_across_iters=True,
    fstar_over_all=False,
    resample_fstar=True,
    guard_margin=0.0,
    max_resamples=200,
):
    device = X_pool.device
    N = X_pool.shape[0]
    obs_noise_var = float(obs_noise_std ** 2)

    used = torch.zeros(N, device=device, dtype=torch.bool)
    used[init_used_idx] = True

    g_obs = torch.Generator(device=device)
    g_obs.manual_seed(seed)

    g_ts = torch.Generator(device=device)
    g_ts.manual_seed(seed + 1337)

    counts = torch.zeros(N, device=device, dtype=torch.long)
    sum_y = torch.zeros(N, device=device, dtype=torch.double)

    counts[init_used_idx] = 1
    sum_y[init_used_idx] = train_Y.squeeze(-1)

    train_X = X_pool[init_used_idx]
    best_obs_raw = float(train_Y.max().item())

    true_best_latent = float(y_latent.max().item())
    history = []

    for t in range(T):
        model.eval()

        if allow_repeats_across_iters:
            exclude = None
        else:
            exclude = used

        sel_idx, stats = propose_batch_ts_rsr(
            model,
            X_pool,
            exclude,
            m,
            obs_noise_var,
            fstar_over_all,
            resample_fstar,
            guard_margin,
            max_resamples,
            g_ts,
        )
        sel_idx = sel_idx.to(dtype=torch.long, device=device)

        if do_diagnostics and (t % diagnostics_every == 0):
            with torch.no_grad():
                post = model.posterior(X_pool)
                var = post.variance.squeeze(-1)
                learned_noise = float(model.likelihood.noise.mean().item())

                var_mean = round(float(var.mean().item()), 2)
                sel_var_mean = round(float(var[sel_idx].mean().item()), 2)
                psi_last = round(float(stats["psi_last"]), 2)
                fstar_last = round(float(stats["fstar_last"]), 2)
                noise_used = round(float(obs_noise_var), 2)
                learned_noise = round(float(learned_noise), 2)

                print(
                    "diag",
                    "t =", t,
                    "var_mean =", var_mean,
                    "sel_var_mean =", sel_var_mean,
                    "psi_last =", psi_last,
                    "fstar_last =", fstar_last,
                    "noise_used =", noise_used,
                    "learned_noise =", learned_noise,
                )

                del post, var

        used[sel_idx] = True
        best_latent_seen = float(y_latent[used].max().item())

        eps = obs_noise_std * torch.randn(
            m,
            1,
            generator=g_obs,
            device=device,
            dtype=train_Y.dtype,
        )

        new_Y = y_latent[sel_idx].unsqueeze(-1) + eps
        new_X = X_pool[sel_idx]
        best_obs_raw = max(best_obs_raw, float(new_Y.max().item()))

        model, train_X, train_Y = refit_with_more_data(
            model,
            train_X,
            train_Y,
            new_X,
            new_Y,
            X_pool,
            counts,
            sum_y,
            sel_idx,
            obs_noise_var,
        )

        history.append(
            {
                "t": t,
                "selected_idx": sel_idx.detach().cpu().tolist(),
                "psi_last": float(stats["psi_last"]),
                "fstar_last": float(stats["fstar_last"]),
                "best_observed_y_raw": best_obs_raw,
                "best_latent_seen": best_latent_seen,
                "true_best_latent": true_best_latent,
                "n_unique": int((counts > 0).sum().item()),
            }
        )

        if (t % 100) == 0:
            psi_last = round(float(history[-1]["psi_last"]), 2)
            best_obs = round(float(best_obs_raw), 2)
            best_latent = round(float(best_latent_seen), 2)
            n_unique = history[-1]["n_unique"]

            print(
                "t =", t,
                "psi_last =", psi_last,
                "best_obs_raw =", best_obs,
                "best_latent =", best_latent,
                "n_unique =", n_unique,
            )

    return model, train_X, train_Y, history