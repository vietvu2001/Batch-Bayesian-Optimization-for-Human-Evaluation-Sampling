import math
import torch
from bo_init import refit_with_more_data


@torch.no_grad()
def kappa0_from_N(N, device, dtype, eps=1e-12):
    q = 1.0 - 1.0 / float(N)
    q = min(max(q, eps), 1.0 - eps)

    q_tensor = torch.tensor(q, device=device, dtype=dtype)
    value = math.sqrt(2.0) * torch.erfinv(2.0 * q_tensor - 1.0)
    return value


@torch.no_grad()
def greedy_gp_bucb_lazy_kappa0(
    mu,
    K_lazy,
    diagK,
    m,
    avail_mask,
    noise_var=1.0,
    jitter=1e-10,
):
    device = mu.device
    dtype = mu.dtype

    selected = []
    M_inv = None

    kappa = kappa0_from_N(mu.numel(), device, dtype)

    ucb_each_step = []
    sigma_each_step = []
    mu_each_step = []

    for k in range(m):
        candidates = torch.where(avail_mask)[0]

        if candidates.numel() == 0:
            raise RuntimeError("No available candidates left.")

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

        sigma_cond = torch.sqrt(var_cond)
        score = mu[candidates] + kappa * sigma_cond

        best_pos = torch.argmax(score)
        best_idx = candidates[best_pos]

        selected.append(int(best_idx))
        avail_mask[best_idx] = False

        ucb_each_step.append(float(score[best_pos].item()))
        sigma_each_step.append(float(sigma_cond[best_pos].item()))
        mu_each_step.append(float(mu[best_idx].item()))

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
        "kappa": float(kappa.item()),
        "ucb_each_step": ucb_each_step,
        "ucb_last": float(ucb_each_step[-1]) if len(ucb_each_step) > 0 else float("nan"),
        "sigma_each_step": sigma_each_step,
        "sigma_last": float(sigma_each_step[-1]) if len(sigma_each_step) > 0 else float("nan"),
        "mu_each_step": mu_each_step,
        "mu_last": float(mu_each_step[-1]) if len(mu_each_step) > 0 else float("nan"),
    }

    return selected, stats


@torch.no_grad()
def propose_batch_gp_bucb_kappa0(
    model,
    X_pool,
    used_mask,
    m=5,
    noise_var=1.0,
    jitter=1e-10,
):
    post = model.posterior(X_pool)
    mu = post.mean.squeeze(-1)
    K_lazy = post.mvn.lazy_covariance_matrix
    diagK = K_lazy.diagonal()

    N = mu.numel()
    avail = torch.ones(N, device=X_pool.device, dtype=torch.bool)

    if used_mask is not None:
        avail = avail & (~used_mask)

    selected, stats = greedy_gp_bucb_lazy_kappa0(
        mu,
        K_lazy,
        diagK,
        m,
        avail,
        noise_var,
        jitter,
    )

    del post, K_lazy, diagK, mu
    if X_pool.is_cuda:
        torch.cuda.empty_cache()

    selected = torch.tensor(selected, device=X_pool.device, dtype=torch.long)
    return selected, stats


def run_pool_bo_loop_gp_bucb_kappa0(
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
    allow_repeats_across_iters=True,
):
    device = X_pool.device
    N = X_pool.shape[0]
    obs_noise_var = float(obs_noise_std ** 2)

    used = torch.zeros(N, device=device, dtype=torch.bool)
    used[init_used_idx] = True

    g_obs = torch.Generator(device=device)
    g_obs.manual_seed(seed)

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

        sel_idx, stats = propose_batch_gp_bucb_kappa0(
            model,
            X_pool,
            exclude,
            m,
            obs_noise_var,
        )
        sel_idx = sel_idx.to(dtype=torch.long, device=device)

        if do_diagnostics and (t % diagnostics_every == 0):
            with torch.no_grad():
                post = model.posterior(X_pool)
                var = post.variance.squeeze(-1)

                var_mean = round(float(var.mean().item()), 2)
                sel_var_mean = round(float(var[sel_idx].mean().item()), 2)
                kappa0 = round(float(stats["kappa"]), 2)

                print(
                    "diag",
                    "t =", t,
                    "var_mean =", var_mean,
                    "sel_var_mean =", sel_var_mean,
                    "kappa0 =", kappa0,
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
                "kappa0": float(stats["kappa"]),
                "best_observed_y_raw": best_obs_raw,
                "best_latent_seen": best_latent_seen,
                "true_best_latent": true_best_latent,
                "n_unique": int((counts > 0).sum().item()),
            }
        )

        if (t % 100) == 0:
            best_obs = round(float(best_obs_raw), 2)
            best_latent = round(float(best_latent_seen), 2)
            n_unique = history[-1]["n_unique"]

            print(
                "t =", t,
                "best_obs_raw =", best_obs,
                "best_latent =", best_latent,
                "n_unique =", n_unique,
            )

    return model, train_X, train_Y, history