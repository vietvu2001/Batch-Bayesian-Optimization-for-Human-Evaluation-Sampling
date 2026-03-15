import torch
from bo_init import refit_with_more_data

OBS_NOISE_STD = 0.2
OBS_NOISE_VAR = OBS_NOISE_STD ** 2


@torch.no_grad()
def estimate_c_t_mc_chunked_safe(
    model,
    Xcand,
    n_init=64,
    chunk=16,
    seed=0,
    guard_margin=1e-8,
    max_total_samples=8192,
    max_doublings=10,
    strict=True,
):
    device = Xcand.device

    if device.type == "cuda":
        devices = [device]
    else:
        devices = []

    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)

        post = model.posterior(Xcand)
        mu = post.mean.squeeze(-1)

        mu_max = mu.max().item()
        target = mu_max + float(guard_margin)

        total_sum = 0.0
        count = 0
        n_target = int(n_init)

        for _ in range(max_doublings + 1):
            n_target = min(n_target, max_total_samples)

            while count < n_target:
                b = min(chunk, n_target - count)
                samples = post.rsample(torch.Size([b])).squeeze(-1)
                max_values = samples.max(dim=1).values
                total_sum += max_values.sum().item()
                count += int(max_values.numel())

            c_hat = total_sum / max(count, 1)

            if c_hat >= target:
                out = torch.tensor(c_hat, device=device, dtype=mu.dtype)
                info = {
                    "cleared": True,
                    "mu_max": mu_max,
                    "target": target,
                    "ct_hat": c_hat,
                    "total_samples": count,
                }
                return out, info

            if n_target >= max_total_samples:
                break

            n_target = min(2 * n_target, max_total_samples)

        c_hat = total_sum / max(count, 1)

        if strict:
            raise RuntimeError("c_t estimator did not clear mu_max + margin within cap.")

        c_safe = max(c_hat, target)
        out = torch.tensor(c_safe, device=device, dtype=mu.dtype)
        info = {
            "cleared": False,
            "mu_max": mu_max,
            "target": target,
            "ct_hat": c_hat,
            "ct_returned": c_safe,
            "total_samples": count,
            "clamped": True,
        }
        return out, info


@torch.no_grad()
def info_gain_from_block(K_SS, noise_var=OBS_NOISE_VAR, jitter=1e-10):
    m = K_SS.shape[0]
    eye = torch.eye(m, device=K_SS.device, dtype=K_SS.dtype)

    M = eye + K_SS / noise_var
    M = M + jitter * eye

    sign, logdet = torch.linalg.slogdet(M)
    return 0.5 * logdet


@torch.no_grad()
def greedy_min_A_minus_lamB_lazy(
    r,
    K_lazy,
    diagK,
    m,
    lam,
    avail_mask,
    noise_var=OBS_NOISE_VAR,
    jitter=1e-10,
):
    device = r.device
    dtype = r.dtype

    selected = []
    sum_r = torch.zeros((), device=device, dtype=dtype)

    M_inv = None
    logdet_M = torch.zeros((), device=device, dtype=dtype)

    for k in range(m):
        candidates = torch.where(avail_mask)[0]
        if candidates.numel() == 0:
            raise RuntimeError("No available candidates left.")

        if k == 0:
            s = 1.0 + diagK[candidates] / noise_var
            s = s.clamp_min(jitter)

            B_new = 0.5 * torch.log(s)
            A_new = r[candidates] ** 2
            obj = A_new - float(lam) * B_new

            best_pos = torch.argmin(obj)
            best_idx = candidates[best_pos]

            selected.append(int(best_idx))
            avail_mask[best_idx] = False

            sum_r = sum_r + r[best_idx]

            s_best = 1.0 + diagK[best_idx] / noise_var
            s_best = s_best.clamp_min(jitter)

            M_inv = torch.ones((1, 1), device=device, dtype=dtype) / s_best
            logdet_M = torch.log(s_best)

        else:
            S = torch.tensor(selected, device=device, dtype=torch.long)

            block = K_lazy[S][:, candidates].to_dense()
            u = block / noise_var
            tmp = M_inv @ u
            quad = (u * tmp).sum(dim=0)

            schur = 1.0 + diagK[candidates] / noise_var - quad
            schur = schur.clamp_min(jitter)

            logdet_new = logdet_M + torch.log(schur)
            B_new = 0.5 * logdet_new

            sum_r_new = sum_r + r[candidates]
            A_new = sum_r_new ** 2
            obj = A_new - float(lam) * B_new

            best_pos = torch.argmin(obj)
            best_idx = candidates[best_pos]

            selected.append(int(best_idx))
            avail_mask[best_idx] = False

            c = K_lazy[S, best_idx].to_dense().reshape(-1) / noise_var
            tmpv = M_inv @ c

            schur_single = 1.0 + diagK[best_idx] / noise_var - (c @ tmpv)
            schur_single = schur_single.clamp_min(jitter)

            old_size = M_inv.shape[0]
            M_new = torch.empty((old_size + 1, old_size + 1), device=device, dtype=dtype)

            M_new[:old_size, :old_size] = M_inv + torch.outer(tmpv, tmpv) / schur_single
            M_new[:old_size, old_size] = -tmpv / schur_single
            M_new[old_size, :old_size] = -tmpv / schur_single
            M_new[old_size, old_size] = 1.0 / schur_single

            M_inv = M_new
            logdet_M = logdet_M + torch.log(schur_single)
            sum_r = sum_r + r[best_idx]

    A = sum_r ** 2
    B = 0.5 * logdet_M

    return selected, A, B


@torch.no_grad()
def select_batch_dinkelbach_greedy_lazy(
    model,
    X_pool,
    m=5,
    noise_var=OBS_NOISE_VAR,
    exclude_mask=None,
    n_mc_ct=64,
    ct_seed=0,
    ct_guard_margin=1e-8,
    ct_max_total_samples=8192,
    ct_strict=False,
    max_outer_iters=25,
    tol=1e-6,
    jitter=1e-10,
):
    post = model.posterior(X_pool)
    mu = post.mean.squeeze(-1)
    K_lazy = post.mvn.lazy_covariance_matrix
    diagK = K_lazy.diagonal()

    N = mu.numel()
    avail = torch.ones(N, device=X_pool.device, dtype=torch.bool)
    if exclude_mask is not None:
        avail = avail & (~exclude_mask)

    c_t, ct_info = estimate_c_t_mc_chunked_safe(
        model,
        X_pool,
        n_mc_ct,
        16,
        ct_seed,
        ct_guard_margin,
        ct_max_total_samples,
        10,
        ct_strict,
    )

    r = c_t - mu

    avail_idx = torch.where(avail)[0]
    top_indices_in_avail = torch.topk(mu[avail_idx], k=m).indices
    topm = avail_idx[top_indices_in_avail]

    K_SS = K_lazy[topm][:, topm].to_dense()
    A0 = r[topm].sum() ** 2
    B0 = info_gain_from_block(K_SS, noise_var, jitter).clamp_min(jitter)
    lam = (A0 / B0).item()

    best = None
    best_ratio = float("inf")

    for _ in range(max_outer_iters):
        avail_local = avail.clone()

        selected, A, B = greedy_min_A_minus_lamB_lazy(
            r,
            K_lazy,
            diagK,
            m,
            lam,
            avail_local,
            noise_var,
            jitter,
        )

        B_safe = B.clamp_min(jitter)
        ratio = (A / B_safe).item()
        gap = (A - float(lam) * B).item()

        if ratio < best_ratio:
            best_ratio = ratio
            best = (selected, A.item(), B.item(), ratio, gap, lam)

        if abs(gap) <= tol:
            break

        lam = ratio

    selected, A_val, B_val, ratio, gap, lam_val = best

    del post, K_lazy, diagK
    if X_pool.is_cuda:
        torch.cuda.empty_cache()

    info = {
        "lambda": lam_val,
        "A": A_val,
        "B": B_val,
        "ratio": ratio,
        "gap": gap,
        "c_t": float(c_t.item()),
        "ct_info": ct_info,
    }

    return selected, info


@torch.no_grad()
def propose_batch_with_sr_over_ig(
    model,
    X_pool,
    used_mask,
    m=5,
    noise_var=OBS_NOISE_VAR,
    n_mc_ct=64,
    ct_seed=0,
):
    selected, stats = select_batch_dinkelbach_greedy_lazy(
        model,
        X_pool,
        m,
        noise_var,
        used_mask,
        n_mc_ct,
        ct_seed,
    )

    selected = torch.tensor(selected, device=X_pool.device, dtype=torch.long)
    return selected, stats


def run_pool_bo_loop(
    model,
    X_pool,
    y_latent,
    train_X,
    train_Y,
    init_used_idx,
    T=50,
    m=5,
    obs_noise_std=OBS_NOISE_STD,
    seed=0,
    n_mc_ct=64,
    do_diagnostics=True,
    diagnostics_every=1,
    print_every=100,
    diag_jitter=1e-12,
    stop_on_true_max=False,
    stop_tol=0.0,
    noise_library=None,
    allow_repeats_across_iters=False,
):
    device = X_pool.device
    N = X_pool.shape[0]
    obs_noise_var = float(obs_noise_std ** 2)

    true_best_latent = float(y_latent.max().item())

    used = torch.zeros(N, device=device, dtype=torch.bool)
    used[init_used_idx] = True

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    counts = torch.zeros(N, device=device, dtype=torch.long)
    sum_y = torch.zeros(N, device=device, dtype=torch.double)

    counts[init_used_idx] = 1
    sum_y[init_used_idx] = train_Y.squeeze(-1)

    train_X = X_pool[init_used_idx]
    best_obs_raw = float(train_Y.max().item())

    history = []

    for t in range(T):
        model.eval()
        should_print = (t % print_every == 0)

        if allow_repeats_across_iters:
            exclude_mask = None
        else:
            exclude_mask = used

        sel_idx, stats = propose_batch_with_sr_over_ig(
            model,
            X_pool,
            exclude_mask,
            m,
            obs_noise_var,
            n_mc_ct,
            seed + 1000 + t,
        )
        sel_idx = sel_idx.to(dtype=torch.long, device=device)

        if do_diagnostics and should_print and (t % diagnostics_every == 0):
            with torch.no_grad():
                post = model.posterior(X_pool)
                var = post.variance.squeeze(-1)
                learned_noise = float(model.likelihood.noise.mean().item())

                K_lazy = post.mvn.lazy_covariance_matrix
                K_SS = K_lazy[sel_idx][:, sel_idx].to_dense()
                d = K_SS.diag().clamp_min(diag_jitter)
                corr = K_SS / torch.sqrt(torch.outer(d, d))

                var_mean = round(float(var.mean().item()), 2)
                sel_var_mean = round(float(var[sel_idx].mean().item()), 2)
                noise_used = round(float(obs_noise_var), 2)
                learned_noise = round(float(learned_noise), 2)

                print(
                    "diag",
                    "t =", t,
                    "var_mean =", var_mean,
                    "sel_var_mean =", sel_var_mean,
                    "noise_used =", noise_used,
                    "learned_noise =", learned_noise,
                )

                del post, var, K_lazy, K_SS, corr

        used[sel_idx] = True
        best_latent_seen = float(y_latent[used].max().item())

        if stop_on_true_max and (best_latent_seen >= true_best_latent - stop_tol):
            history.append(
                {
                    "t": t,
                    "selected_idx": sel_idx.detach().cpu().tolist(),
                    "ratio": float(stats["ratio"]),
                    "IG": float(stats["B"]),
                    "A_num": float(stats["A"]),
                    "lambda": float(stats["lambda"]),
                    "gap": float(stats["gap"]),
                    "c_t": float(stats["c_t"]),
                    "best_observed_y_raw": best_obs_raw,
                    "best_latent_seen": best_latent_seen,
                    "true_best_latent": true_best_latent,
                    "n_unique": int((counts > 0).sum().item()),
                    "stopped": True,
                }
            )

            best_latent_seen_print = round(best_latent_seen, 2)

            print("STOP at t =", t, "best_latent_seen =", best_latent_seen_print)
            break

        new_X = X_pool[sel_idx]

        if noise_library is None:
            eps = obs_noise_std * torch.randn(
                m,
                1,
                generator=g,
                device=device,
                dtype=train_Y.dtype,
            )
        else:
            eps = obs_noise_std * noise_library[sel_idx, t]

        new_Y = y_latent[sel_idx].unsqueeze(-1) + eps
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
                "ratio": float(stats["ratio"]),
                "IG": float(stats["B"]),
                "A_num": float(stats["A"]),
                "lambda": float(stats["lambda"]),
                "gap": float(stats["gap"]),
                "c_t": float(stats["c_t"]),
                "best_observed_y_raw": best_obs_raw,
                "best_latent_seen": best_latent_seen,
                "true_best_latent": true_best_latent,
                "n_unique": int((counts > 0).sum().item()),
                "stopped": False,
            }
        )

        if should_print:
            ratio_print = round(history[-1]["ratio"], 2)
            ig_print = round(history[-1]["IG"], 2)
            best_obs_print = round(best_obs_raw, 2)
            best_latent_print = round(best_latent_seen, 2)
            n_unique_print = history[-1]["n_unique"]

            print(
                "t =", t,
                "ratio =", ratio_print,
                "IG =", ig_print,
                "best_obs_raw =", best_obs_print,
                "best_latent =", best_latent_print,
                "n_unique =", n_unique_print,
            )

    if len(history) > 0:
        print("n_unique =", history[-1]["n_unique"])
    else:
        print("n_unique =", int((counts > 0).sum().item()))

    return model, train_X, train_Y, history