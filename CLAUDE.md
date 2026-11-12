# ECE520 final project

## gmqaoa_graver

`gmqaoa_graver/` holds the experiment pipeline, analysis and dashboard for "GM-QAOA as the Graver
sampler in GAMA". See `gmqaoa_graver/README.md` for how to run it. Python env: conda `gmqaoa_graver`
(`environment.yml`); run tests with `python -m pytest` from `gmqaoa_graver/`.

Frozen design decisions — do not change without asking Collin:

- **Names.** `A` (n_rows × n_vars), kernel box {-2,-1,0,1} per variable, `m` = zero-cost box points
  (zero vector counted), `rho = m / 4^n_vars`, `P0(p)`. "Starts" are initial feasible solutions for
  augmentation — never "seeds". `rng_seed` is for random numbers; "restarts" are optimizer restarts.
- **Encodings.** `binary`: 2 qubits, x = -2 + q0 + 2 q1. `domain_wall`: 3 qubits, valid 000/100/110/111,
  x = -2 + q0 + q1 + q2. Kernel QUBO cost C(x) = ||A x||².
- **GM-QAOA on valid states only.** |s> = U_S|0> uniform over valid encodings (Hadamards; or one Ry and
  two controlled-Ry per domain-wall register). Round: exp(-iγC) then U_S (I − (1 − e^{-iβ})|0><0|) U_S†.
  γ, β on [0, 2π). Initial state always uniform; no warm-started initial states in the main experiment.
- **Angles trained per instance, never transferred.** Loss is a parameter (expected cost or CVaR_α),
  computed exactly from the simulated distribution. Training cost = number of loss evaluations, reported in
  its own column, never folded into shot counts.
- **Post-processing.** Keep zero-cost samples, decode, drop the zero vector, canonicalize sign (first
  nonzero entry positive), keep the ⊑-minimal vectors collected so far. Score against the true Graver
  basis separately, up to sign.
- **Augmentation.** GAMA first-improvement with unit steps: scan each element and its negation; move when
  x + g stays in bounds and lowers the objective; repeat. Scan order = random priority per element, fixed
  within a replicate.
- **Starts.** Gurobi on min ||A x − b||² with `PoolSearchMode=2`; per objective the optimum is removed;
  within a replicate starts are nested (first k is a prefix of first k+1) in random order.
- **Sufficiency.** Sufficient with k starts if augmentation from at least one of the first k starts ends at
  the Gurobi optimum. S*(k) = smallest number of zero-cost shots with a sufficient set, from prefixes of one
  long stream per replicate. Sufficiency is not monotone; later flips back are counted and reported.
- **Censoring.** S* > cap is censored, never imputed. Report the censored fraction; medians and quartiles
  from Kaplan–Meier (`lifelines`); open marker at the cap where the median is not reached.
- **Theory to verify, not assume.** Exact fairness over zero-cost states; P0 identical across encodings at
  fixed angles; cost-level simulator equals full statevector; S*(k) in zero-cost shots depends only on the
  instance for any fair sampler (so main curves use uniform sampling of enumerated zero-cost states);
  (2p+1)²·rho is a plotted reference only. A failed validation test means stop and ask, not loosen the test.
- **Box asymmetry.** Class probabilities come from the enumeration (0, 1 or 2 box representatives per sign
  class); report the box ceiling.
- **Scope.** Noiseless simulation, hardware-agnostic. No IBM Quantum token, no cloud. Baselines: uniform
  sampling and simulated annealing (`dwave-samplers`, binary encoding only).
- **Credentials.** Never in results, config hashes, logs, on-screen errors, or git. `.env` is git-ignored.
