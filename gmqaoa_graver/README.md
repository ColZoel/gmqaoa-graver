# gmqaoa_graver — GM-QAOA as the Graver sampler in GAMA

Can Grover-mixer QAOA replace the quantum annealer that GAMA uses to sample Graver-basis
elements, and what does it cost in shots and circuit depth? Everything here is noiseless
simulation. Frozen design decisions are recorded in `../CLAUDE.md`.

## Setup

```bash
conda env create -f environment.yml
conda activate gmqaoa_graver
pip install -e .
python -m pytest            # 120 tests, about 30 s
```

4ti2 is only needed to regenerate `cache/graver/*.json`; the cached Graver bases are committed.
Gurobi falls back to the size-limited license that ships with `gurobipy`, which is enough for
every instance here.

## Running

```bash
python -m gmq.cli instances                                         # instance table
python -m gmq.cli run --config config/smoke.yaml --out results_smoke   # smoke test, a few seconds
python -m gmq.cli run --out results --jobs 4                        # full experiment (config/default.yaml)
python -m gmq.cli analyze --out results                             # figures (PDF) and tables (.tex, .csv) -> outputs/
streamlit run dashboard/app.py                                      # dashboard
python -m gmq.cli license                                           # which Gurobi license is active
```

A run is resumable: it writes one set of parquet parts per instance under
`results/parts/<config_hash>/` and skips instances that already have them. Runs with different
configs append under their own hash. Reruns are bit-for-bit reproducible.

Any config file is merged over `config/default.yaml`, so it only needs the keys it changes.

## Output tables (`results/`)

| file | one row per | contents |
|---|---|---|
| `results.parquet` | config hash × instance × encoding × sampler × p × loss × α × replicate × objective × k | `s_star_zero` (NaN when censored), `censored`, `cap_zero`, `s_star_total`, `total_kind`, `flips_back`, `sufficient_at_cap`, `p0`, `rng_seed` |
| `metrics.parquet` | config hash × instance × encoding × sampler × p × loss × α | instance facts (`m`, `rho`, `ceiling`, …), `p0`, fairness (`phi_*`, `tvd_*`, with `fairness_kind` exact/sampled), training cost (`n_loss_evals`), angles, circuit resources |
| `curves.parquet` | config hash × instance × stream × replicate × shot budget × k | `recovery_frac`, `suff_share`, `full_recovery_zero` |

`uniform` and `gmqaoa` are exactly fair, so their rows share one zero-cost stream per replicate
(`stream = fair`); their total shots are zero-cost shots ÷ P0 (`total_kind = expected`). `sa` and
`gmqaoa_sv` (real shots sampled from the Aer statevector) have their own streams and observed totals.

## Layout

```
config/        default.yaml (every default), smoke.yaml
src/gmq/       graver, instances, encoding, samplers, postprocess, augment, sufficiency, oracle,
               qaoa, theory, runner, analysis, tradeoffs, plots, creds, cli
dashboard/     Streamlit app: Explore, Tradeoffs, Run, Settings
tests/         one file per build phase
cache/graver/  4ti2 output, committed
results/, outputs/   generated, git-ignored
```

## Tradeoff curves

`python -m gmq.cli analyze` also writes five `fig_tradeoff_*.pdf` figures and `tab_pareto.tex`; the dashboard's
**Tradeoffs** page plots any two cost metrics with the Pareto frontier. All of it is derived from the existing
tables (`src/gmq/tradeoffs.py`), nothing is rerun:

* expected total shots = KM median of S*(k) ÷ P0(p); a median not reached is carried as a lower bound (open marker);
* gate volume = total shots × CX per circuit; training gates = loss evaluations × 1024 nominal shots × CX per
  circuit, summed over the depths trained on the way to p, kept as a separate column;
* domain-wall settings for instances outside the ablation reuse the binary P0, S* and training cost (identical
  across encodings) with circuit resources transpiled in the analysis layer and cached in `cache/circuits.json`.

## Things worth knowing

* **Training cost** is reported as loss evaluations (`n_loss_evals`, `n_loss_evals_cum`), never folded into shots.
* **Censoring.** A replicate whose collected set never becomes sufficient within the cap has
  `censored = True` and `s_star_zero = NaN`. Summaries use Kaplan–Meier (`lifelines`).
* **Small instances cannot have 20 feasible points** (`row3` has at most 3). The right-hand side is
  resampled until the feasible set reaches `min(20, largest fibre that exists)`; `feasible_target_met` records it.
* **Box ceiling.** The box {-2,…,1} cannot hold a Graver element with both a +2 and a −2 entry.
  `ceiling` is the reachable fraction of G(A); `ceiling_usable` restricts to elements that fit inside the
  problem bounds; `reachable_sufficient_share` says whether the reachable elements alone reach the optimum.
* **Warm start across depths.** The trained p−1 angles are extended two ways: zero-padded (keeps the loss
  from getting worse) and interpolated (INTERP). Zero-padding alone is a stationary point for the Grover
  mixer, so it cannot be the only warm start.
* **Credentials** typed in the dashboard stay in session memory unless "Remember on this machine" is ticked;
  then they go to `.env` (git-ignored, mode 600). They are passed to Gurobi as environment parameters and
  never reach results, config hashes or logs.
