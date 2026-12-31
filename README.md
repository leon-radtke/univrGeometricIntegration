## Repository for the seminar course "Geometric methods for differential equations and learning applications"

[`sympnet.py`](sympnet.py) collects `SympNet_paper.ipynb` and `SympNet.ipynb`
in one notebook-style Python file. Edit the plain settings at the top, then run
`python sympnet.py` in an environment with PyTorch, NumPy, SciPy, Matplotlib and tqdm.
The notebooks are kept as references.

- `use_potential=True`, `derived_init=False`, `mup=False`: paper notebook setup.
- `use_potential=False`: direct ReLU shears, with independent `derived_init` and `mup` switches.
- `run_lr_sweep=True`: sweep reference learning rates and use the selected rate.
- `run_rollouts=True`: optional T=10 and T=100 trajectory/energy plots.
- `compare_mlp=True`: also train and plot the residual MLP from `SympNet.ipynb`.
- Only the first gamma is used when `derived_init=False` or `use_potential=True`.
- `system="tao"` or `system="henon_heiles"`: choose the Hamiltonian system.
  The corresponding default time step is 0.5 or 1.0, respectively.

For a convergence comparison, set `run_convergence_comparison=True` and
`use_potential=False`. The script runs standard and derived initialization for
each width, depth, gamma and seed, using the existing optimization settings.
It plots mean train and test MSE across seeds against Adam epochs, with one
color per width, solid lines for standard initialization and dashed lines for
derived initialization. `convergence_eval_every` controls how often MSE is
recorded; epoch 0 and the last Adam epoch are always included. Each depth and
gamma gets a separate plot, and `convergence_results.json` contains the
per-seed histories and settings.

Set `lbfgs_iterations=0` for Adam alone. Otherwise, each Adam curve is linked
to its post-L-BFGS MSE (× for standard, + for derived) at the Adam epoch count
plus the L-BFGS iteration limit. For example, 5000 Adam epochs and a limit of
500 L-BFGS iterations put the marker at 5500. The connecting line shows only
the two endpoints, not intermediate L-BFGS losses. The endpoint position uses
the configured limit, which may exceed the number of iterations actually run.
If `run_lr_sweep=True`, the sweep uses the `derived_init` setting and
its chosen learning rate is shared by both initializations for that gamma.
The standard-initialization runs also use the configured gamma for MuP scaling
when `mup=True`. Evaluation on the test set during training is intended for
comparison; avoid choosing hyperparameters from it if an untouched test set is
needed.

Data are loaded from `data/tao.npz` or `data/henon_heiles.npz`, depending on
the selected system, or generated and saved once if missing. Hénon–Heiles
figures use an output directory with `_henon_heiles` appended to the experiment
name, so they do not overwrite Tao figures. The same uniform initial-state
sampling settings apply to both systems. Hénon–Heiles trajectories can escape
to infinity, so long rollouts may fail for some initial states; adjust the
sampling region or rollout horizon when studying bounded trajectories.
Changing generation settings requires choosing another `data_file`; a mismatched
cache raises an error. Every figure is saved under `output/`; tqdm shows training
progress, with MSE and elapsed time summarized per run. MuP uses the notebook's
relative Adam LR rule; the MLP keeps its original fixed-LR protocol.
Both notebooks implement Tao's quartic 4D
system at timestep 0.5; their harmonic-oscillator introduction is stale. The paper
settings follow the current notebook, rather than an independently checked paper.

- More details about the lecture notes can be found here: [Lecture Notes](https://davidemurari.com/teaching/)
- Details about the course are here: [UniVR web page](https://www.di.univr.it/?ent=seminario&id=6405)

To access the code examples you can proceed in one of the three following options:
- If you are (a bit) experienced with GitHub you can Fork the repository and then work on it locally
![Fork](assets/fork.png)

- If you have never worked with GitHub but are already setup to work with Python scripts and notebooks on your computer, you can download the repository as a .zip folder and work on your computer.
![Zip](assets/zip.png)

- If you do not have the computer setup to work with Python scripts and notebooks, you can open the notebooks from this page, and click on the button ![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg) appearing on each of them. You will then access Google Colab which allows to run the code without having to do anything locally. 
![Colab](assets/colab.png)
