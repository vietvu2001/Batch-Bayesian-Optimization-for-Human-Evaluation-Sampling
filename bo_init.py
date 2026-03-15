import copy
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood

torch.set_default_dtype(torch.double)

OBS_NOISE_STD = 0.2
OBS_NOISE_VAR = OBS_NOISE_STD ** 2


def pick_random_init(X, init_n=20, seed=0):
    g = torch.Generator(device=X.device)
    g.manual_seed(seed)

    n = X.shape[0]
    perm = torch.randperm(n, generator=g, device=X.device)
    return perm[:init_n]


def fit_new_gp(train_X, train_Y, obs_noise_var=OBS_NOISE_VAR):
    train_Yvar = torch.full_like(train_Y, obs_noise_var)

    model = SingleTaskGP(
        train_X,
        train_Y,
        train_Yvar=train_Yvar,
        outcome_transform=Standardize(m=1),
    )

    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    return model


@torch.no_grad()
def posterior_mean_var(model, Xcand):
    post = model.posterior(Xcand)
    mean = post.mean.squeeze(-1)
    var = post.variance.squeeze(-1)
    return mean, var


def rebuild_model_same_hypers(old_model, train_X, train_Y, train_Yvar):
    outcome_transform = copy.deepcopy(old_model.outcome_transform)

    new_model = SingleTaskGP(
        train_X,
        train_Y,
        train_Yvar=train_Yvar,
        outcome_transform=outcome_transform,
    )

    new_model.mean_module.load_state_dict(old_model.mean_module.state_dict())
    new_model.covar_module.load_state_dict(old_model.covar_module.state_dict())

    new_model.eval()
    for param in new_model.parameters():
        param.requires_grad_(False)

    return new_model


def refit_with_more_data(
    model,
    train_X,
    train_Y,
    new_X,
    new_Y,
    X_pool,
    counts,
    sum_y,
    new_idx,
    obs_noise_var=OBS_NOISE_VAR,
):
    y_new = new_Y.squeeze(-1)

    counts[new_idx] = counts[new_idx] + 1
    sum_y[new_idx] = sum_y[new_idx] + y_new

    observed_idx = torch.where(counts > 0)[0]
    train_X_new = X_pool[observed_idx]

    avg_y = sum_y[observed_idx] / counts[observed_idx].double()
    train_Y_new = avg_y.unsqueeze(-1)

    avg_noise_var = obs_noise_var / counts[observed_idx].double()
    train_Yvar_new = avg_noise_var.unsqueeze(-1)

    model_new = rebuild_model_same_hypers(
        model,
        train_X_new,
        train_Y_new,
        train_Yvar_new,
    )

    return model_new, train_X_new, train_Y_new


def build_gp_and_posterior(X, y_true, seed=0, init_n=20):
    X = X.to(dtype=torch.double)
    y_true = y_true.reshape(-1).to(dtype=torch.double, device=X.device)

    init_idx = pick_random_init(X, init_n, seed)
    train_X = X[init_idx]

    noise = OBS_NOISE_STD * torch.randn(
        init_n,
        1,
        device=X.device,
        dtype=torch.double,
    )
    train_Y = y_true[init_idx].unsqueeze(-1) + noise

    model = fit_new_gp(train_X, train_Y, OBS_NOISE_VAR)
    mu, var = posterior_mean_var(model, X)

    return model, init_idx, train_X, train_Y, mu, var