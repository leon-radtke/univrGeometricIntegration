"""SympNet_paper.ipynb and SympNet.ipynb, collected in one notebook-style script.
Edit the settings below, then run: python sympnet.py
"""

from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from tqdm import tqdm

####### MODEL SETTINGS ########
use_potential = False       # True: paper notebook; False: direct ReLU shears
derived_init = True
mup = True                 # Independent of derived_init for direct shears

####### WIDTHS, DEPTHS, GAMMAS #####
d = 2                      # State is (q1, q2, p1, p2), with dimension 2*d.
dtype = torch.float64
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
reference_width = 80
# widths = [80, 500, 1000]
widths = [80, 500, 1000]
depths = [2, 4]
seeds = [0, 1, 2]
gammas = [0.25, 0.5]

###### OPTIMIZATION #####
learning_rate = 1e-2
training_epochs = 1000
lbfgs_iterations = 500
# lr_decay = 1e-2
lr_decay = 0.398
clip_norm = 10
print_every = 100

###### CONVERGENCE COMPARISON ######
run_convergence_comparison = True  # Compare standard and derived initialization instead of the usual experiment.
convergence_eval_every = 10        # Record epoch 0, every N Adam epochs, and the final epoch.

###### LR SWEEP #####
run_lr_sweep = False        # If True, use its selected LR for the width sweep.
learning_rates = [1e-3, 3e-3, 5e-3, 1e-2, 3e-2, 5e-2, 1e-1, 3e-1]
reference_depth = 2
reference_epochs = 5000
reference_lbfgs_iterations = 500
reference_seed = 42

###### DATA #######
system = "henon_heiles"             # "tao" or "henon_heiles"
if system not in ("tao", "henon_heiles"):
    raise ValueError("system must be 'tao' or 'henon_heiles'.")
dt = {"tao": 0.5, "henon_heiles": 1.0}[system]
num_samples = 6000
train_size = 1000
validation_size = 1000
data_seed = 42
split_seed = 42
lower, upper = -1.0, 1.0
rtol, atol = 1e-12, 1e-12
data_file = Path("data") / f"{system}.npz"
exp_no = "014"
exp_descr = "convergence_speed_comparison_lr_decay_0_398_1000_epochs"
file_name = exp_no + "_" + exp_descr
output_dir = Path("output") / (file_name if system == "tao" else f"{file_name}_{system}")

####### COMPARISON WITH MLP ######
run_rollouts = False        # Optional T=10 and T=100 plots.
compare_mlp = False         # Also train the notebook's residual MLP.
horizons = [10, 100]
plot_gamma, plot_depth = gammas[0], depths[0]
plot_width, plot_seed = widths[-1], seeds[0]
mlp_width, mlp_depth = 29, 4
mlp_epochs, mlp_lr, mlp_seed = 1000, 1e-2, 42

########## TESTS #########
# These rules describe direct shears, not the paper's potential gradients.
if use_potential and (derived_init or mup):
    raise ValueError("For the paper setup, set derived_init=False and mup=False.")
assert d == 2, "Both systems have two positions and two momenta."
assert all(type(flag) is bool for flag in (use_potential, derived_init, mup, run_lr_sweep, run_rollouts, compare_mlp, run_convergence_comparison))
assert isinstance(convergence_eval_every, int) and convergence_eval_every > 0
if run_convergence_comparison and use_potential:
    raise ValueError("The convergence comparison requires direct shears (use_potential=False).")
assert all(isinstance(n, int) and n > 0 for n in (num_samples, train_size, validation_size, reference_width))
assert 0 < train_size and 0 < validation_size and train_size + validation_size < num_samples
assert all(np.isfinite(v) and v > 0 for v in (dt, rtol, atol))
assert np.isfinite(lower) and np.isfinite(upper) and lower < upper
assert print_every > 0 and widths and depths and seeds and gammas
assert all(isinstance(s, int) and s >= 0 for s in seeds)
assert len(set(seeds)) == len(seeds), "Repeated seeds would duplicate runs."
if (not derived_init or use_potential) and not run_convergence_comparison:
    gammas = gammas[:1]
    print(f"Gamma sweep disabled: using gamma={gammas[0]:g}", flush=True)
if (run_rollouts or compare_mlp) and not run_convergence_comparison:
    assert plot_gamma in gammas and plot_depth in depths and plot_width in widths and plot_seed in seeds
    assert horizons and all(T > 0 and np.isclose(T / dt, round(T / dt)) for T in horizons)
output_dir.mkdir(parents=True, exist_ok=True)


###### HAMILTONIAN DYNAMICS #####
def tao_hamiltonian(q, p):
    q1, q2 = q
    p1, p2 = p
    return 0.5 * ((q1**2 + 1)*(p1**2 + 1) + (q2**2 + 1)*(p2**2 + 1) + q1*q2*p1*p2)


def tao_dynamics(t, y):
    q1, q2, p1, p2 = y
    return [p1*(q1**2 + 1) + 0.5*q1*q2*p2,
            p2*(q2**2 + 1) + 0.5*q1*q2*p1,
            -q1*(p1**2 + 1) - 0.5*q2*p1*p2,
            -q2*(p2**2 + 1) - 0.5*q1*p1*p2]


def henon_heiles_hamiltonian(q, p):
    q1, q2 = q
    p1, p2 = p
    return 0.5 * (p1**2 + p2**2) + 0.5 * (q1**2 + q2**2) + q1**2 * q2 - q2**3 / 3


def henon_heiles_dynamics(t, y):
    q1, q2, p1, p2 = y
    return [p1, p2, -q1 - 2*q1*q2, -q2 - q1**2 + q2**2]


if system == "tao":
    hamiltonian, dynamics, system_id = tao_hamiltonian, tao_dynamics, "tao-quartic-v1"
else:
    hamiltonian, dynamics, system_id = henon_heiles_hamiltonian, henon_heiles_dynamics, "henon-heiles-v1"


###### DATA LOADING #######
data_settings = dict(system=system_id, state_dim=2*d,
                     distribution="numpy-PCG64-uniform", samples=num_samples,
                     step_size=dt, data_seed=data_seed, lower=lower, upper=upper,
                     method="DOP853", rtol=rtol, atol=atol)
if data_file.exists():
    with np.load(data_file, allow_pickle=False) as saved:
        if json.loads(saved["metadata"].item()) != data_settings:
            raise ValueError(f"{data_file} has different data settings. Choose another data_file to generate new data.")
        x0, x1 = saved["x"].copy(), saved["y"].copy()
    print(f"Data: loaded {num_samples} samples from {data_file}", flush=True)
else:
    x0 = np.random.default_rng(data_seed).uniform(lower, upper, (num_samples, 2*d))
    x1 = np.empty_like(x0)
    for i in tqdm(range(num_samples), desc="Generate data", unit="sample", dynamic_ncols=True):
        sol = solve_ivp(dynamics, [0, dt], x0[i], method="DOP853", rtol=rtol, atol=atol)
        if not sol.success or not np.isfinite(sol.y[:, -1]).all():
            raise RuntimeError(f"Integration failed for sample {i}: {sol.message}")
        x1[i] = sol.y[:, -1]
    data_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_file, x=x0, y=x1, metadata=json.dumps(data_settings))
    print(f"Data: saved {num_samples} samples to {data_file}", flush=True)
assert x0.shape == x1.shape == (num_samples, 2*d)
assert x0.dtype == x1.dtype == np.float64 and np.isfinite(x0).all() and np.isfinite(x1).all()

##### TRAINING, EVAL, TEST DATA SPLIT #####
indices = torch.randperm(num_samples, generator=torch.Generator().manual_seed(split_seed)).numpy()
train_indices, val_indices, test_indices = np.split(indices, [train_size, train_size + validation_size])
x_train, y_train = [torch.tensor(a[train_indices], dtype=dtype, device=device) for a in (x0, x1)]
x_val, y_val = [torch.tensor(a[val_indices], dtype=dtype, device=device) for a in (x0, x1)]
x_test, y_test = [torch.tensor(a[test_indices], dtype=dtype, device=device) for a in (x0, x1)]
print(f"Device: {device} | samples: train={len(x_train)}, validation={len(x_val)}, test={len(x_test)}", flush=True)

fig, axes = plt.subplots(1, d, figsize=(10, 4))
for i, ax in enumerate(axes):
    ax.scatter(x0[train_indices, i], x0[train_indices, i+d], s=5, label="Initial")
    ax.scatter(x1[train_indices, i], x1[train_indices, i+d], s=5, label="Updated")
    ax.set(xlabel=f"q{i+1}", ylabel=f"p{i+1}")
    ax.legend()
fig.tight_layout()
fig.savefig(output_dir / "training_data.png")
plt.close(fig)

#### MODEL ARCHITECTURES ######
def compute_std(width, gamma):
    s0 = (2 / (reference_width * (d + 2)))**0.25
    return s0 * (width / reference_width)**(-gamma)


class Potential(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 2*width, dtype=dtype),
                                 nn.Tanh(),
                                 nn.Linear(2*width, width, dtype=dtype),
                                 nn.Tanh(),
                                 nn.Linear(width, 1, bias=False, dtype=dtype))

    def forward(self, x):
        return self.net(x)

    def gradient(self, x):
        return torch.func.grad(lambda z: self(z).sum())(x)


class SymplecticBlock(nn.Module):
    def __init__(self, width, n_layers, use_potential, derived_init, gamma):
        super().__init__()
        self.use_potential = use_potential
        if use_potential:
            self.F, self.G = Potential(width), Potential(width)
        else:
            self.A, self.B = nn.Linear(d, width, dtype=dtype), nn.Linear(d, width, dtype=dtype)
            self.alpha = nn.Linear(width, 1, bias=False, dtype=dtype)
            self.beta = nn.Linear(width, 1, bias=False, dtype=dtype)
            if derived_init:
                nn.init.normal_(self.A.weight, std=compute_std(width, gamma))
                nn.init.normal_(self.B.weight, std=compute_std(width, gamma))
                nn.init.zeros_(self.A.bias)
                nn.init.zeros_(self.B.bias)
                nn.init.normal_(self.alpha.weight, std=1 / n_layers)
                nn.init.normal_(self.beta.weight, std=1 / n_layers)

    def forward(self, q, p):
        if self.use_potential:
            q = q - self.G.gradient(p)  # Paper notebook's PQ order/signs.
            p = p - self.F.gradient(q)
        else:
            p = p - F.linear(self.alpha.weight * F.relu(self.A(q)), self.A.weight.T)
            q = q - F.linear(self.beta.weight * F.relu(self.B(p)), self.B.weight.T)
        return q, p

###### SYMPLECTIC NETWORK ###### 
class SymplecticNetwork(nn.Module):
    def __init__(self, width, n_layers, use_potential, derived_init, gamma):
        super().__init__()
        if not (isinstance(width, int) and width > 0 and isinstance(n_layers, int) and n_layers > 0):
            raise ValueError("width and n_layers must be positive integers")
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and nonnegative")
        if use_potential and derived_init:
            raise ValueError("Derived initialization is defined for the direct shears.")
        self.width, self.use_potential, self.gamma = width, use_potential, gamma
        self.blocks = nn.ModuleList([SymplecticBlock(width, n_layers, use_potential, derived_init, gamma)
                                     for _ in range(n_layers)])

    def forward(self, y):
        if y.ndim != 2 or y.shape[1] != 2*d:
            raise ValueError(f"Expected states of shape (batch, {2*d})")
        q, p = y.split(d, dim=-1)
        for block in self.blocks:
            q, p = block(q, p)
        return torch.cat((q, p), dim=-1)

######### REFERENCE MLP FOR COMPARISON ########
class MLP(nn.Module):
    def __init__(self, width, n_layers):
        super().__init__()
        assert isinstance(width, int) and width > 0 and isinstance(n_layers, int) and n_layers > 0
        self.step_sizes = nn.Parameter(torch.rand(n_layers, dtype=dtype))
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(2*d, width, dtype=dtype),
                                                            nn.Tanh(),
                                                            nn.Linear(width, 2*d, bias=False, dtype=dtype)) for _ in range(n_layers)])

    def forward(self, y):
        # Index the parameter here; construction-time tensor views can become stale.
        for step, block in zip(self.step_sizes, self.blocks):
            y = y + step.abs() * block(y)
        return y


########## TRAINING ###########
def train_model(model, lr, epochs, lbfgs_iters, mup, decay, clip, epoch_callback=None):
    assert np.isfinite(lr) and lr > 0 and isinstance(epochs, int) and epochs > 0
    assert isinstance(lbfgs_iters, int) and lbfgs_iters >= 0
    assert 0 < decay <= 1 and (clip is None or clip > 0)
    started = perf_counter()
    model.to(device)
    if mup:
        if not isinstance(model, SymplecticNetwork) or model.use_potential:
            raise ValueError("MuP scaling here is defined for the direct shears.")
        ratio, gamma = model.width / reference_width, model.gamma
        """
        Algebraically the same as referenced version of mup scalings for weights and biases and alphas
            mu_W, mu_b = (width*sigma_alpha*sigma_W)^-1
        and
            mu_alpha = (width*sigma_W^2)^-1
        where
            sigma_W = s0*r^-gamma
        and 
            sigma_alpha = 1/L
        """
        weight_factor, alpha_factor = ratio**(gamma - 1), ratio**(2*gamma - 1)
        assert np.isfinite(weight_factor) and np.isfinite(alpha_factor) and weight_factor > 0 and alpha_factor > 0
        weights = [p for name, p in model.named_parameters() if not name.endswith(("alpha.weight", "beta.weight"))]
        alphas = [p for name, p in model.named_parameters() if name.endswith(("alpha.weight", "beta.weight"))]
        optimizer = torch.optim.Adam([{"params": weights, "lr": lr * weight_factor},
                                      {"params": alphas, "lr": lr * alpha_factor}])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=decay**(1 / epochs))
    val_history = []
    if epoch_callback is not None:
        epoch_callback(0, model)
    progress = tqdm(range(epochs), desc="  Adam", unit="epoch", dynamic_ncols=True, leave=False)
    for epoch in progress:
        model.train()
        optimizer.zero_grad()
        loss = F.mse_loss(model(x_train), y_train)
        if not torch.isfinite(loss):
            raise RuntimeError("Training diverged: nonfinite loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip is not None else float("inf"),
                                       error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val = F.mse_loss(model(x_val), y_val).item()
        if not np.isfinite(val):
            raise RuntimeError("Training diverged: nonfinite validation loss.")
        val_history.append(val)
        if epoch_callback is not None:
            epoch_callback(epoch + 1, model)
        if epoch == 0 or (epoch + 1) % print_every == 0 or epoch == epochs - 1:
            progress.set_postfix_str(f"val MSE={val:.3e}")
    if lbfgs_iters:
        model.train()
        optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iters,
                                           history_size=50, line_search_fn="strong_wolfe")
        def closure():
            optimizer_lbfgs.zero_grad()
            loss = F.mse_loss(model(x_train), y_train)
            if not torch.isfinite(loss):
                raise RuntimeError("L-BFGS diverged: nonfinite loss.")
            loss.backward()
            progress.update(1)
            return loss
        with tqdm(desc="  L-BFGS", unit="eval", dynamic_ncols=True, leave=False) as progress:
            optimizer_lbfgs.step(closure)
    model.eval()
    with torch.no_grad():
        final_val = F.mse_loss(model(x_val), y_val).item()
    if not np.isfinite(final_val):
        raise RuntimeError("Nonfinite final validation loss.")
    print(f"  Validation MSE: Adam={val_history[-1]:.3e} | final={final_val:.3e} | elapsed={perf_counter() - started:.1f}s", flush=True)
    return val_history, final_val

####### LR SWEEP ##########
def sweep_learning_rates(gamma):
    results = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, lr in enumerate(learning_rates, 1):
        print(f"\nLR sweep {i}/{len(learning_rates)} | gamma={gamma:g} | width={reference_width} | lr={lr:g}", flush=True)
        torch.manual_seed(reference_seed)
        model = SymplecticNetwork(reference_width, reference_depth, use_potential, derived_init, gamma)
        history, final_val = train_model(model, lr, reference_epochs, reference_lbfgs_iterations,
                                         mup, lr_decay, clip_norm)
        results[lr] = {"val_history": history, "adam_mse": history[-1], "final_mse": final_val}
        ax.plot(range(1, len(history)+1), history, label=f"lr={lr:g}")
    metric = "final_mse" if reference_lbfgs_iterations else "adam_mse"
    best_lr = min(results, key=lambda lr: results[lr][metric])
    ax.set(yscale="log", xlabel="Adam epoch", ylabel="Validation MSE", title=f"LR sweep, gamma={gamma}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"lr_sweep_gamma_{gamma}.png")
    plt.close(fig)
    print(f"Selected LR: {best_lr:g} | validation MSE={results[best_lr][metric]:.3e}", flush=True)
    return best_lr, results


##### TRAJECTORY PLOTS ########
def generate_plots(ic, model, T, name):
    if T <= 0 or not np.isclose(T / dt, round(T / dt)):
        raise ValueError("T must be a positive integer multiple of dt")
    times = np.arange(round(T / dt) + 1) * dt
    initial = ic.detach().cpu().numpy()
    sol = solve_ivp(dynamics, [0, T], initial, t_eval=times, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    reference = sol.y.T
    param = next(model.parameters())
    state = ic.to(device=param.device, dtype=param.dtype)[None]
    predicted = [initial.copy()]
    model.eval()
    with torch.no_grad():
        for _ in times[1:]:
            state = model(state)
            if not torch.isfinite(state).all():
                raise RuntimeError(f"{name} rollout diverged at T={T}")
            predicted.append(state[0].cpu().numpy().copy())
    predicted = np.asarray(predicted)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, coordinate in enumerate(["q1", "q2", "p1", "p2"]):
        color = f"C{i}"
        axes[0].plot(times, reference[:, i], color=color, label=f"{coordinate} reference")
        axes[0].plot(times, predicted[:, i], color=color, linestyle="--", label=f"{coordinate} predicted")
    for i in range(d):
        axes[1].plot(reference[:, i], reference[:, i+d], color=f"C{i}", label=f"(q{i+1},p{i+1}) reference")
        axes[1].plot(predicted[:, i], predicted[:, i+d], color=f"C{i}", linestyle="--", label="predicted")
    axes[2].plot(times, hamiltonian(reference[:, :d].T, reference[:, d:].T), label="Reference")
    axes[2].plot(times, hamiltonian(predicted[:, :d].T, predicted[:, d:].T), linestyle="--", label="Predicted")
    axes[0].set(xlabel="Time", ylabel="Coordinate")
    axes[1].set(xlabel="q", ylabel="p")
    axes[2].set(xlabel="Time", ylabel="Energy")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.suptitle(f"{name}, T={T}")
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}_T{T}.png")
    plt.close(fig)


def run_convergence_experiment():
    """Compare both initializations using the same settings and seeds."""
    from matplotlib.lines import Line2D

    results = []
    total = len(gammas) * len(depths) * len(widths) * len(seeds) * 2
    for gamma in gammas:
        chosen_lr = learning_rate
        if run_lr_sweep:
            print(f"LR sweep uses derived_init={derived_init}; its selected LR is shared by both initializations.", flush=True)
            chosen_lr, _ = sweep_learning_rates(gamma)
        for depth in depths:
            fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
            colors = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, len(widths)))
            for width, color in zip(widths, colors):
                for is_derived in (False, True):
                    runs = []
                    for seed in seeds:
                        print(f"\nConvergence {len(results)+1}/{total} | gamma={gamma:g} | depth={depth} | width={width} | seed={seed} | derived_init={is_derived} | lr={chosen_lr:g}", flush=True)
                        torch.manual_seed(seed)
                        model = SymplecticNetwork(width, depth, use_potential, is_derived, gamma)
                        history = {"epochs": [], "train_mse": [], "test_mse": []}

                        def record(epoch, current_model):
                            if epoch % convergence_eval_every != 0 and epoch != training_epochs:
                                return
                            current_model.eval()
                            with torch.no_grad():
                                train_mse = F.mse_loss(current_model(x_train), y_train).item()
                                test_mse = F.mse_loss(current_model(x_test), y_test).item()
                            if not np.isfinite(train_mse) or not np.isfinite(test_mse):
                                raise RuntimeError("Nonfinite convergence MSE.")
                            history["epochs"].append(epoch)
                            history["train_mse"].append(train_mse)
                            history["test_mse"].append(test_mse)

                        train_model(model, chosen_lr, training_epochs, lbfgs_iterations,
                                    mup, lr_decay, clip_norm, epoch_callback=record)
                        with torch.no_grad():
                            final = {"train_mse": F.mse_loss(model(x_train), y_train).item(),
                                     "test_mse": F.mse_loss(model(x_test), y_test).item()}
                        run = dict(gamma=gamma, depth=depth, width=width, seed=seed,
                                   derived_init=is_derived, learning_rate=chosen_lr,
                                   history=history, final_mse=final)
                        results.append(run)
                        runs.append(run)
                    for ax, metric in zip(axes, ("train_mse", "test_mse")):
                        mean = np.mean([run["history"][metric] for run in runs], axis=0)
                        ax.plot(runs[0]["history"]["epochs"], mean, color=color,
                                linestyle="--" if is_derived else "-")
                        if lbfgs_iterations:
                            final_mean = np.mean([run["final_mse"][metric] for run in runs])
                            final_x = training_epochs + lbfgs_iterations
                            # This segment links endpoints; intermediate L-BFGS losses are not recorded.
                            ax.plot([training_epochs, final_x], [mean[-1], final_mean], color=color,
                                    linestyle="--" if is_derived else "-")
                            ax.plot(final_x, final_mean,
                                    marker="+" if is_derived else "x", color=color, linestyle="none",
                                    markersize=8, markeredgewidth=2)
            for ax, label in zip(axes, ("Train MSE", "Test MSE")):
                ax.set(yscale="log", ylabel=label)
                ax.grid(alpha=0.3)
                if lbfgs_iterations:
                    ax.axvline(training_epochs, color="0.5", linestyle=":", alpha=0.7)
            handles = [Line2D([0], [0], color=c, label=f"Width {w}") for w, c in zip(widths, colors)]
            handles += [Line2D([0], [0], color="black", linestyle="-", label="Standard init"),
                        Line2D([0], [0], color="black", linestyle="--", label="Derived init")]
            if lbfgs_iterations:
                handles.extend([Line2D([0], [0], color="black", marker="x", linestyle="none",
                                       label="Standard after L-BFGS"),
                                Line2D([0], [0], color="black", marker="+", linestyle="none",
                                       label="Derived after L-BFGS"),
                                Line2D([0], [0], color="0.5", linestyle=":",
                                       label="L-BFGS starts; endpoints linked")])
            axes[0].legend(handles=handles, fontsize="small", ncol=2)
            if lbfgs_iterations:
                final_x = training_epochs + lbfgs_iterations
                axes[-1].set_xlim(0, final_x * 1.02)
                ticks = [tick for tick in axes[-1].get_xticks() if 0 <= tick <= final_x]
                axes[-1].set_xticks(sorted(set(ticks + [training_epochs, final_x])))
                axes[-1].set_xlabel("Adam epochs, then L-BFGS iteration limit (endpoint only)")
            else:
                axes[-1].set_xlabel("Adam epochs")
            fig.suptitle(f"Convergence: {depth} blocks, gamma={gamma:g} (mean of {len(seeds)} seed(s))")
            fig.tight_layout()
            fig.savefig(output_dir / f"convergence_gamma_{gamma}_depth_{depth}.png")
            plt.close(fig)
    settings = dict(widths=widths, depths=depths, gammas=gammas, seeds=seeds,
                    training_epochs=training_epochs, lbfgs_iterations=lbfgs_iterations,
                    learning_rate=learning_rate, run_lr_sweep=run_lr_sweep,
                    sweep_derived_init=derived_init if run_lr_sweep else None,
                    mup=mup, lr_decay=lr_decay, clip_norm=clip_norm,
                    convergence_eval_every=convergence_eval_every,
                    data_settings=data_settings, train_size=train_size,
                    validation_size=validation_size, split_seed=split_seed)
    with (output_dir / "convergence_results.json").open("w") as f:
        json.dump({"settings": settings, "runs": results}, f, indent=2)


##### EXPERIMENT ######
if run_convergence_comparison:
    run_convergence_experiment()
    print(f"\nPlots and convergence data saved: {output_dir}", flush=True)
else:
    models, test_mses, train_losses, parameter_counts, lr_results = {}, {}, {}, {}, {}
    total_runs = len(gammas) * len(depths) * len(widths) * len(seeds)
    for gamma in gammas:
        chosen_lr = learning_rate
        if run_lr_sweep:
            chosen_lr, lr_results[gamma] = sweep_learning_rates(gamma)
        for depth in depths:
            for width in widths:
                errors, train_errors = [], []
                for seed in seeds:
                    print(f"\nRun {len(models)+1}/{total_runs} | gamma={gamma:g} | depth={depth} | width={width} | seed={seed} | lr={chosen_lr:g}", flush=True)
                    torch.manual_seed(seed)
                    model = SymplecticNetwork(width, depth, use_potential, derived_init, gamma)
                    history, final_val = train_model(model, chosen_lr, training_epochs, lbfgs_iterations,
                                                     mup, lr_decay, clip_norm)
                    with torch.no_grad():
                        train_loss = F.mse_loss(model(x_train), y_train).item()
                        test_mse = F.mse_loss(model(x_test), y_test).item()
                    count = sum(p.numel() for p in model.parameters())
                    print(f"  Test MSE: {test_mse:.3e} | parameters={count:,}", flush=True)
                    models[gamma, depth, width, seed] = model.cpu()
                    errors.append(test_mse)
                    train_errors.append(train_loss)
                test_mses[gamma, depth, width] = errors
                train_losses[gamma, depth, width] = train_errors
                parameter_counts[depth, width] = count
                std = np.std(errors, ddof=1) if len(errors) > 1 else 0.0
                print(f"  Across {len(seeds)} seeds: test MSE mean={np.mean(errors):.3e} | std={std:.3e}", flush=True)


    ##### PAPER PLOT #####
    fig, axes = plt.subplots(2, len(gammas), figsize=(6*len(gammas), 10), squeeze=False)
    for row, (mses, ylabel) in zip(axes, [(test_mses, "Test MSE"), (train_losses, "Train MSE")]):
        for ax, gamma in zip(row, gammas):
            for depth in depths:
                counts = [parameter_counts[depth, width] for width in widths]
                means = [np.mean(mses[gamma, depth, width]) for width in widths]
                stds = [np.std(mses[gamma, depth, width], ddof=1) if len(seeds) > 1 else 0.0 for width in widths]
                ax.errorbar(counts, means, yerr=stds, marker="o", capsize=3, label=f"{depth} blocks")
            if derived_init or mup:
                ax.set(xscale="log", yscale="log", xlabel="Trainable parameters", ylabel=ylabel, title=f"gamma={gamma}")
            else:
                ax.set(xscale="log", yscale="log", xlabel="Trainable parameters", ylabel=ylabel, title=f"Standard Init")
            ax.legend()
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "test_and_train_mse_vs_parameters.png")
    plt.close(fig)

    ##### TRAJECTORY PLOT ######
    if run_rollouts or compare_mlp:
        ic = x_test[0]
        model = models[plot_gamma, plot_depth, plot_width, plot_seed]
        for T in horizons:
            generate_plots(ic, model, T, "symplectic")
    if compare_mlp:
        print(f"\nMLP comparison | depth={mlp_depth} | width={mlp_width} | seed={mlp_seed} | lr={mlp_lr:g}", flush=True)
        torch.manual_seed(mlp_seed)
        model_mlp = MLP(mlp_width, mlp_depth)
        # The notebook MLP uses fixed LR, no clipping, and no L-BFGS.
        train_model(model_mlp, mlp_lr, mlp_epochs, 0, False, 1.0, None)
        with torch.no_grad():
            print(f"  Test MSE: {F.mse_loss(model_mlp(x_test), y_test).item():.3e}", flush=True)
        for T in horizons:
            generate_plots(ic, model_mlp, T, "mlp")
    print(f"\nPlots saved: {output_dir}", flush=True)
