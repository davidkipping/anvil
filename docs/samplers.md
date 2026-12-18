# Samplers: which, when, and how

## ChEES-HMC (gradient-based flagship)

{class}`anvil.ChEESHMC` implements Hoffman & Sountsov's (AISTATS 2021)
GPU-native HMC. Three quantities adapt simultaneously during warmup from
*cross-chain* statistics — a step size (dual averaging on the harmonic
mean of per-chain acceptance, target 0.651), a shared trajectory length
(stochastic ascent on the ChEES criterion), and a diagonal preconditioner
(an EMA of the cross-chain mean and of the variance about each iteration's
own mean; the variance is accumulated centred because `E[u²] − E[u]²` in
float32 loses a narrow posterior that sits away from u = 0) — then all
freeze for the recorded phase.

The design keeps every chain's control flow identical: the
trajectory-length jitter is a single per-iteration scalar from a Halton
sequence, so all chains run the same number of leapfrog steps each
iteration. On a smooth target it reaches 0.60 bulk ESS per draw with zero
divergences (measured: 10-D correlated Gaussian, ρ = 0.5, 1024 chains ×
300 draws after 500 of warmup, two seeds; `tests/test_chees.py` asserts
the weaker > 0.2).

**Practical guidance:**

- Requires an MLX-differentiable log density (autodiff is automatic; see
  the gradient notes below).
- **Initialize tightly** — a small ball (~10⁻³ in scaled units) around a
  preliminary optimizer fit: `anvil.optimize(target).ball(n)`, or
  `.laplace_starts(n)` for a curved posterior (see {doc}`optimize`). On likelihoods with flat plateaus (e.g. a
  transit model where a chain's proposed transits miss the data
  entirely), wide initializations strand chains at zero gradient, which
  collapses the shared step size and stalls the run.
- Cap `max_leapfrog` (≈128) so a misadapted warmup cannot spend 1000
  gradient evaluations per iteration.
- Watch `results.extras["n_divergent"]`; nonzero means the geometry is
  fighting you (funnels, cusps). Neal's funnel is deliberately kept as a
  known-hard test: anvil's requirement is that diagnostics *flag* it,
  not that it be silently sampled.

### Why ChEES-HMC can lose to a gradient-free move

On the bundled transit problem the stretch move wins on wall-clock
despite ChEES-HMC having ~80× better ESS *per draw*. The reason is worth
understanding, because it tells you which sampler to reach for.

ChEES-HMC adapts a **diagonal** preconditioner. That removes each
parameter's scale but cannot remove *correlations between* parameters —
and the transit posterior is full of them (`b`–`a` −0.96, `q1`–`q2`
−0.95, `r`–`b` +0.92). Measured, the diagonal preconditioner does its
job perfectly (it matches every posterior sd to three digits) and still
leaves a condition number of ~500–1500 in the correlation matrix. HMC
must then buy roughly √cond leapfrog steps per draw to cross the
posterior — measured mean L ≈ 39, against √1546 = 39.3. The stretch move
is *affine-invariant*, so it pays nothing for those correlations; that,
and nothing else, is its advantage here.

The natural fix is a dense (full-covariance) mass matrix, and on
correlated posteriors it works exactly as theory predicts — measured on
a correlated Gaussian, L collapses from 36 to 1 and ESS per gradient
improves **40×**. Whether it rescues a *transit* posterior depends on the system. For the
hot Jupiter in `examples/elome_hotjupiter.py` it does: that
posterior is correlated but essentially uncurved (max whitened skew
0.07), and dense takes it from 38 leapfrog steps per draw to 3, a
measured 6.8× in ESS/s. For a longer-baseline warm Jupiter it does not:
there the scaled semi-major axis keeps skew 2.2 and excess kurtosis 13.6
after whitening, so the posterior is **curved** rather than merely
correlated, no global mass matrix can linearize it, L stays at 30 and the
gain falls to 1.85×.

**The practical rule.** Use {func}`anvil.whitened_shape` on a pilot
sample. It whitens by the sample covariance — removing exactly the linear
part a dense mass matrix would remove — and reports what is left:

```python
skew, exkurt = anvil.whitened_shape(pilot.get_chain(flat=True))
```

* both near zero → correlated but Gaussian-ish; turn on `dense=True`;
* large → the posterior is curved, no global preconditioner will save
  you, and an affine-invariant ensemble move is likely the better buy
  (better still, reparameterize the curvature away: {doc}`flow` does that
  with a trained normalizing flow). Measured: ~0.01 on a
  correlated Gaussian, 1.9 on the transit posterior.

### Using a dense mass matrix

```python
sampler = anvil.HMCSampler(n_chains, dim, log_prob, dense=True)
# or, at the kernel level:
kernel = anvil.ChEESHMC(target, dense=True)
```

Off by default; enabling it changes nothing else about the sampler. The
covariance is estimated across chains during warmup and frozen with
everything else. It is held factored as Σ = S·R·S so that float32 only
ever sees the correlation matrix R, never the covariance itself — on the
transit posterior those have condition numbers of ~10³ and ~10⁷
respectively, and the second would not survive single precision.

Measured gains, ESS per gradient evaluation:

| posterior | leapfrog steps: diagonal → dense | gain |
|---|---:|---:|
| correlated Gaussian, ρ = 0.9 | 11 → 3 | 5× |
| correlated Gaussian, ρ = 0.99 | 36 → 1 | 40× |
| hot-Jupiter transit, uncurved (max \|skew\| 0.07) | 38 → 3 | **6.8×** |
| warm-Jupiter transit, curved (\|skew\| 2.2) | 30 → 30 | 1.85× |

The last two rows are both transit fits, and the difference between them
is entirely curvature — which is why it is worth measuring rather than
guessing.

Two guards fire automatically. With fewer than `4 × dim` chains the
cross-chain covariance is mostly noise, so the kernel warns and falls back
to the diagonal preconditioner. Above `dim = 512` it warns that the
O(dim²) work per leapfrog step may outweigh the preconditioning gain. A
singular correlation matrix is absorbed by an escalating ridge rather than
raising.

## Ensemble moves (gradient-free fallback)

{class}`anvil.EnsembleKernel` runs Goodman-Weare stretch and
differential-evolution moves, vectorized with the red-black scheme: half
the ensemble updates simultaneously against the frozen other half, then
vice versa — two batched likelihood calls per iteration, detailed balance
intact. Both moves are affine-invariant (identical behavior under any
linear reparameterization) and need no tuning; DE also proposes
occasional full jumps between modes.

**The default is half each.** Until 0.15.0 it was the stretch move alone,
emcee's default. Measured with 512 walkers, 2 seeds per row, effective
samples per second (worst parameter):

| posterior | stretch only | stretch 0.8 / DE 0.2 | half each | DE only |
|---|---|---|---|---|
| two modes (6-D Gaussians, 10 sd apart), all walkers started in the minority mode | stuck: mode fraction 0.44–0.48 wrong | 9,500–9,700 | 19,200 | 22,000–22,900 |
| curved two-mode banana, same start | stuck: 0.54–0.56 wrong | 1,800–2,300 | 2,700–3,700 | 6,100–7,100 |
| spherical transit, flow coordinates | 3,400–3,500 | 5,200–5,300 | 7,700–7,800 | 11,100 |
| grazing transit, flow coordinates | 2,200–2,500 | 4,200–4,300 | 5,600–6,200 | 7,800 and 2,100 |
| oblate transit, flow coordinates | 116–121 (R-hat 1.03) | 161–255 | 183–602 | 172–312 |

The stretch move alone cannot jump between separated modes, and was the
slowest mixture everywhere. DE alone was fastest on smooth posteriors but
erratic on the grazing transit, with more walkers stranded in the tails,
so the default keeps half of each. Without a flow, on the curved transit
posteriors, no mixture converged in 40,000 iterations, though R-hat
improved with more DE. For emcee's behaviour pass
`moves=[(anvil.StretchMove(), 1.0)]`.

Use it when: gradients are unavailable, the model has kinks or plateaus,
or you want a robust first look from a wide initialization. Constraints:
even walker count, `n_walkers ≥ 2·dim` (enforced), and thousands of
walkers to feed the GPU.

```python
kernel = anvil.EnsembleKernel(
    target,
    moves=[(anvil.StretchMove(a=2.0), 0.7), (anvil.DEMove(), 0.3)],
)
```

A sensible expensive-posterior workflow: burn in with the ensemble
from a wide initialization, then hand the tightened ensemble to ChEES-HMC
for production draws — both kernels share the same state layout.

(model-failure)=
## What to return when the model fails

Most real targets have corners where the model cannot be evaluated — an
unphysical geometry, a solver that does not converge, a float32 overflow.
What the log-density returns there matters more than it looks, and two
choices that seem harmless are not.

**A constant failure value is a flat region, not a rejection.** Returning,
say, `-1e30` everywhere the model fails makes that region perfectly flat,
and samplers accept moves *within* a flat region. The stretch move's
acceptance on a flat density is `min(1, z^(d-1))`, so outward moves are
always taken: a walker that lands there drifts outwards until it reaches
float32's largest finite number and stays. Measured on a 4-D Gaussian that
fails beyond radius 25, with half of 64 walkers started at radius 30: 13
were lost, pinned near 3×10³⁸.

**A failure value much larger than the Jacobian swallows it.**
`TransformedLogDensity` adds the target's value and the log-Jacobian in
float32, and float32's resolution near `1e30` is about `7e22`. The Jacobian —
which correctly prefers smaller `|u|` — and any explicit prior are rounded
away, so the failure region has no direction at all.

**What to do instead.** If the target returns a finite failure value, make
it *slope back towards feasibility*, make the slope *relative* so float32 can
resolve it at that magnitude, and `stop_gradient` it, since its true
derivative is of the same enormous order and would wreck an HMC trajectory:

```python
failed = -1e30 * (1.0 + mx.stop_gradient(mx.log1p(mx.mean(v * v, axis=-1))))
logp = mx.where(model_ok, model_logp, failed)
```

The slope is only ever selected on failed evaluations, so wherever the model
succeeds, values and gradients are unchanged. On the example above it takes
lost walkers from 13 to 0. Returning `-inf` instead is also valid — every
move into or between failed states is then rejected exactly — but under
ChEES a non-finite state is a divergence, and a chain that starts there can
only leave if a proposal happens to land somewhere finite.

**What anvil does about it.** Since 0.6.0 no kernel accepts a proposal at a
non-finite position, whatever the target returns there; a chain that ends
warmup far below the ensemble in log-probability makes
{func}`~anvil.warmup_report` return `LOST CHAINS`, naming them, instead of a
verdict about warmup length (it used to say `TOO SHORT` — advice that only
lets lost chains drift further — or even `OK`); and
`anvil.diagnose(chain, log_prob=results.get_log_prob())` lists them next to
R-hat, so a bad R-hat arrives with its likely cause.
{func}`anvil.diagnostics.lost_chains` is the check itself. The check judges an *eager* re-evaluation of
the target at the final positions as well as the record the kernel keeps,
because the two can disagree: at a float32 feasibility edge a compiled graph
and its eager twin round differently enough to decide between an ordinary
value and a failure. Measured on a Gaussian-process likelihood, a chain whose
record said −17,000 evaluated to −6.8×10³⁰ at the same position, so a check
reading only the record was blind to it. `results.extras["lost_chains"]`
carries the same judgement for the end of a run. One limit worth knowing: the
relative test measures distance from the median, so an ensemble split close
to half-and-half between a stranded group and a healthy one can put the
median between them and flag neither; the fixed `-1e29` floor catches only
chains at a failure *sentinel*, not stranded-but-finite ones. A shared step
size collapsed to ~1e-8 is the other tell.

**Why one chain can collapse the step size, and what is and is not
guarded.** ChEES adapts one step size for all chains from the *harmonic*
mean of their acceptance, which deliberately lets the worst chain pull the
step down until it mixes. Two cases follow:

- A chain at a non-finite log-density or a failure sentinel (≤ −1e29)
  accepts nothing at *any* step size, so it pinned the statistic near zero
  forever. Measured: one such chain of 64, with a `-inf` failure value, drove
  the step size to exactly 0 and froze every chain. Since 0.7.0 such chains
  are left out of the statistic; the step size then matches a clean run, and
  the stranded chain itself usually escapes. Healthy runs are bit-identical.
- A *finite* chain in a pathologically rough region — measured on a
  Gaussian-process likelihood near its float32 feasibility edge — does
  accept, but only at a step size around 1e-7, and the harmonic mean
  faithfully shrinks the step for all 64 chains to serve it. This is not
  guarded: excluding it would need a statistic that stops honouring the
  worst chain, which would also weaken the straggler protection the funnel
  relies on. If one or two chains sit thousands of log-units below the bulk
  and the step size has collapsed, re-initialize those chains. `warmup_report` also uses each chain's log-probability *history*: a chain
far below the bulk that closed at least a quarter of its gap over the last
third of warmup is reported as still climbing (verdict `TOO SHORT`, since
longer warmup should bring it in), not lost. The distinction has a limit: a
chain with a flat last third can still jump into the bulk later — measured on
a Gaussian-process target, two chains flagged as stranded at the end of
warmup were back in the bulk by the end of the run. So treat the warmup
verdict as a warning and `results.extras["lost_chains"]`, judged after
sampling, as the decisive list. anvil reports lost
chains; it does not silently re-seed them, because that would also hide a
target that fails over much of its prior.

## Gradients and autodiff

Any likelihood written end-to-end in MLX ops is differentiable via
`mx.grad`/`mx.vjp`; anvil obtains all per-chain gradients in one
forward+backward pass. Caveats that matter in practice:

- External calls (numpy, compiled libraries) break the chain — MLX ops
  only.
- Iterative solvers need *fixed* iteration counts.
- Branch with `mx.where`, and sanitize the arguments of *both* branches:
  `mx.where` evaluates both sides, and a NaN in the inactive branch
  poisons the gradient even though the forward value is fine.
- Never let a numpy scalar into the graph (convert closure constants
  with `float(...)`): it silently forces evaluation and breaks
  `mx.compile`.

### When MLX refuses to compile the step

MLX fuses long elementwise chains into one Metal kernel, and past a certain
length that kernel needs more argument buffers than Metal provides. Instead
of splitting the fusion, MLX raises

```
RuntimeError: [compile] Too many inputs/outputs fused in the Metal Compiled
primitive which exhausted the available argument buffers for the kernel.
```

The target is fine — it evaluates correctly uncompiled, value and gradient —
and the error is raised at *evaluation* rather than at the compiled call,
which is why it used to surface mid-warmup after setup had been paid for.
`run` now catches exactly this, warns once, and continues with the step
uncompiled, evaluating each call so the unfused graph never spans more than
one step (without that, L leapfrog steps of a large target exceed Metal's
buffer limit — measured). Each step is slower, and
`results.extras["compile_refused"]` records that it happened.

What the fallback promises is the same *distribution*, not the same draws.
ChEES is bit-identical compiled or not, because it draws its momentum
outside the compiled leapfrog. Kernels that draw inside their compiled step
— the ensemble moves, random-walk Metropolis — are not, and the reason is
MLX's: `mx.random.normal` with the same key returns values 6×10⁻⁶ apart
compiled versus eager. One step agrees to round-off with no accept decision
flipped; over a run the draws diverge the way any float32 perturbation
does, and the posterior agrees. Both are asserted in
`tests/test_compile_fallback.py`. A kernel
remembers the refusal, so later runs and resumes do not pay for the failed
trace again. If you know a target is refused, `compile_step=False` skips the
attempt.

`compile_step=False` now reaches every kernel. Before, it only governed the
kernels the engine compiles itself (`RandomWalkMetropolis`); `ChEESHMC` and
`EnsembleKernel` compiled their own graphs regardless, so the flag was a
silent no-op for exactly the kernels most likely to hit this. Measured on
the target that provoked it (a six-generator collapsed limb-darkening model
at 128 chains): ChEES failed identically with and without the flag; only
the global `mx.disable_compile()` worked. That is fixed, and the flag means
one thing everywhere. Since 0.12.0 `run`'s default is `compile_step=None`,
which keeps whatever `kernel.compile_step` already says, so setting the
attribute on the kernel is honoured too; an explicit True or False to
`run` still wins. It is written to the kernel and stays there: after
`run(kernel, ..., compile_step=False)`, a later `run(kernel, ...)` on the
same object is uncompiled as well, until True is passed.

A refusal is not the only way compilation can fail. A `log_prob` that
leaves MLX part-way (NumPy, `.item()`, `float()`, host control flow on
array values) forces an evaluation inside the trace, which MLX reports as
`[eval] Attempting to eval an array during function transformations`.
There is nothing to fall back to in that case, since the graph was never
built; since 0.12.0 the first compiled step re-raises it as a
`ValueError` that names the cause and the remedy. For a gradient-free
method (the ensemble kernel, random-walk Metropolis, {func}`anvil.smc`,
{func}`anvil.bridge_evidence`, `run_mcmc`) the remedy is
`compile_step=False`. For ChEES and {func}`anvil.optimize` it is not:
uncompiled they run, but no gradient flows through the part computed
outside MLX, so they see only the Jacobian's and the priors' gradient.
Measured on a three-parameter Gaussian written in NumPy, ChEES still drew
from the right distribution but adapted its step to 0.004 where the MLX
version of the same target gets 1.07. A gradient method needs the target
in `mlx.core` ops.

## Measured performance

Benchmark (M2 Max, 6-parameter trapezoid transit over 10⁵ points; minimum
bulk ESS per second of total wall time, warmup included;
`benchmarks/bench_transit.py`):

| sampler | wall [s] | min ESS | max R-hat | ESS/s | vs emcee |
|---|---:|---:|---:|---:|---:|
| ensemble, stretch+DE (GPU, 128 walkers) | 36 | 123,917 | 1.001 | 3,469 | 215× |
| ChEES-HMC, dense mass (GPU, 512 chains) | 75 | 90,156 | 1.003 | 1,203 | 75× |
| emcee (CPU fp64 numpy, 64 walkers) | 336 | 5,427 | 1.014 | 16 | — |

Sustained-GPU throughput swings ~2× with thermal state, and emcee's own
ESS/s varies several-fold across repeats, so treat the ratios as
order-of-magnitude. The trapezoid's kinks are near ChEES-HMC's worst
case; on smooth models the ranking flips — and see the
correlation/curvature discussion above for *why* the gradient-free move
competes at all here.

## How much warmup do you need?

Warmup is pure overhead — it produces no samples — but cutting it too far
biases everything downstream, so guessing is the wrong move in both
directions. `run()` records a cheap trace of the warmup phase (cross-chain
spread, acceptance, step size; one host sync per probe, 40 by default) and
{func}`anvil.warmup_report` reads it back:

```python
res = anvil.run(kernel, target, u0, n_warmup=1000, n_samples=500)
print(anvil.warmup_report(res))
```

```
WarmupReport over 1000 warmup iterations
  cross-chain spread settled : iteration 310
  final mean acceptance      : 0.374
  spread-estimate noise floor: 6.3% (128 chains)
  LONGER THAN NEEDED: the spread settled by iteration 310; roughly 620
  warmup iterations would do for this problem and initialization
```

Two traps it is built around, both of which caught out an earlier attempt
at this:

- **The cross-chain spread is itself a noisy estimate**, with relative
  error ~1/√(2·n_chains) — 6% at 128 chains. A fixed 5% convergence band
  is *below the noise floor* and would never be satisfied, making every
  run look unconverged. The tolerance scales with chain count.
- **A stalled chain looks perfectly converged**, because a chain that has
  stopped moving has a perfectly stable spread. Worse, a stalled *HMC*
  chain has acceptance near **one**, not near zero, since arbitrarily
  small steps are always accepted — so acceptance alone points the wrong
  way. The test that works is whether the spread ever moved off its
  starting value at all; if it did not, the verdict is `INCONCLUSIVE`
  rather than a confident "cut your warmup". A real stalled run looks like
  this: spread frozen at the initialization ball, acceptance 0.98, step
  size 7×10⁻⁶.

Verdicts are `OK`, `LONGER THAN NEEDED`, `TOO SHORT`, `INCONCLUSIVE`,
`LOST CHAINS` and `FAILED`. Pass `warmup_probes=0` to skip the recording entirely.

Note what this deliberately is *not*: automatic warmup termination. Given
that a stalled run is indistinguishable from a converged one on spread
alone, stopping warmup automatically would risk silently biased posteriors
— so anvil measures and tells you, and leaves the decision with you.

## Pipelining the sampling loop

Every sampling iteration normally ends in a blocking `mx.eval`, which is a
GPU round-trip with a ~167 µs floor *regardless of how much work it waits
on*. When a target's per-iteration GPU work is comparable to that floor,
the barrier — not the likelihood — is what you are paying for.

`run(..., pipeline=N)` keeps `N` iterations in flight and copies stored
frames out `N` steps behind, by which time they have landed. Measured at
512–1024 chains, median of interleaved repeats:

| GPU work / iteration | speedup at depth 2 |
|---|---:|
| ~200–300 µs (analytic posteriors, small-N fits) | **1.9–2.5×** |
| ~1.7 ms | 1.0× |
| ~8 ms (100k-point transit) | 1.0× |

Depth 2 is the sweet spot; depth 1 captures about half of it and depth 4
adds nothing. Peak memory was identical at every depth on the targets
measured. The default `pipeline="auto"` times the first few iterations and
enables it only where it pays, reporting the decision when `progress` is
on; pass an integer to override.

**Results are bit-identical at any depth** — pipelining changes when
arrays are evaluated, never what is computed, and `tests/test_engine.py`
asserts exact equality across all three kernels rather than checking it
statistically.

This applies to the sampling phase only. Warmup keeps its barrier because
adaptation reads freshly-computed parameters back on the host each
iteration, so pipelining it would mean adapting from stale ones — a
change in what the sampler does, not just when.

## Continuing a run instead of restarting it

The usual convergence loop is: run, check R-hat and ESS, and if they are
short, run longer. Restarting pays warmup again every round and — worse —
produces a *different* Markov chain, whose draws cannot honestly be
concatenated with the first attempt's. `resume=` extends the same chains
with the same frozen adaptation:

```python
res1 = anvil.run(kernel, target, u0, n_warmup=400, n_samples=200, seed=1)
if anvil.diagnose(res1.get_chain()).ess_bulk.min() < 400:
    res2 = anvil.run(kernel, target, resume=res1, n_samples=400)
    draws = np.concatenate([res1.get_chain(), res2.get_chain()])
```

`resume=` takes a `Results` (or a `ResumeState` from
{func}`anvil.load_state`) and continues from its final positions, cached
log-probabilities and gradients, with `final_params` — step size,
trajectory length, and the diagonal or dense preconditioner — held exactly
as warmup left them. `n_warmup` defaults to 0 on a resume, since the
fresh-run default of 500 is not a request to re-adapt; an *explicit*
nonzero one raises rather than being silently discarded, because
re-adapting would break precisely the continuity being asked for. `u0` is
not used (pass it anyway and it is checked for a matching shape). On a 400-warmup, 512-chain ChEES run,
extending rather than restarting removes a ~50% tax from every round.

**The key stream continues.** This is the part that is easy to get silently
wrong. Keys are derived from `(seed, iteration, role)`, and the sampling
loop draws `key(n_warmup + t)` — so a naive resume with `n_warmup=0` would
redraw the *warmup* keys, correlating the continuation with the adaptation
phase it is meant to follow. Every `Results` therefore carries
`iters_consumed` (warmup plus `n_samples × thin`, accumulated across
resumes) and a continuation offsets from it. `seed` defaults to the one
recorded in the state; pass a different one to fork a segment deliberately.

`accept_fraction` and both divergence counts describe the resumed segment
alone — aggregate across rounds yourself.

Ensemble runs resume too (their `make_params` is empty, so there is little
to freeze), and the host-side bookkeeping that is not in the params rides
along in `kernel_ckpt`: ChEES's Halton jitter index, the ensemble's
move-mixing draw count. Restarting either of those would replay a sequence
the first segment had already used.

(changing-target)=
### Changing the target between segments

The other half of a Gibbs scheme is a block the target *holds* rather than
samples — and so is a tempering β, a swapped dataset, or a retrained
surrogate. Change it between `run` calls and anvil picks it up; change it
during a run and it will not.

The reason is worth knowing, because the failure mode is silent.
`mx.compile` treats everything a traced function reads that is not an
argument as a trace-time constant: arrays held on the target, Python floats,
closure variables. A kernel that compiles at construction — `ChEESHMC` and
`EnsembleKernel` both do — therefore went on returning the log-density of
the target it first traced. A *large* change then froze the chains (the
stale proposal scores far below the fresh current point, so nothing is
accepted); a *small* change was worse, because acceptance, R-hat and ESS all
stayed healthy while the chains sampled the previous target. Measured on a
unit Gaussian whose mean moved 0 → 0.5 between segments: draws centred on
0.000 instead of 0.500, with 85% of chains moving.

`run` now calls {meth}`~anvil.kernels.base.Kernel.retrace` with the target as
the first thing it does on every call, discarding those graphs, and a resume also recomputes the cached
log-density so neither half of the Metropolis comparison can be stale. For
an unchanged target both are no-ops in effect — asserted bit-identical
against a freshly constructed kernel — and 100 consecutive retraced segments
showed no drift in time or memory. A kernel that compiles its own graphs
(`self_compiled = True`) must override `retrace()`; the base implementation
warns if it has not.

Two costs that are deliberate: `retrace(target)` is the *first* call `run`
makes on the kernel — before `init` or `attach` — so it binds this run's
target and nothing the kernel then computes, compiled helper or not, can see
a graph that predates it; and a segment driven through `with_positions`
evaluates the target twice — once there, once at the start of `run` —
rather than trusting an "already fresh" tag that would be wrong the moment
the target changes between the two calls. One evaluation per segment
against the hundreds × L the segment performs.

Two limits to know:

- A target changed **during** a run is not picked up until the next call.
  `reanchor_every` is not a workaround: it refreshes the cached log-density
  while the compiled proposal keeps the old target, which leaves the
  Metropolis step comparing two different distributions.
- `RandomWalkMetropolis` was never affected, because it lets the engine
  compile its step, and the engine does that afresh on every call. That is
  the distinction the fix follows.

### Moving the chains between segments

A resume does not have to continue from where the chains stopped.
`ResumeState.with_positions(u, target)` returns the same state with the
chains somewhere else and every cached per-chain quantity recomputed
there:

```python
rs = res.resume_state()
u_new = my_exact_move(np.array(rs.state["u"]))        # your move, your RNG
res2 = anvil.run(kernel, target, resume=rs.with_positions(u_new, target),
                 n_samples=400)
```

This is the seam for composing a move anvil cannot see with anvil's
sampling. The motivating case is multimodality that HMC cannot cross: if
your model has a parameter whose conditional you can enumerate — a
per-epoch transit time whose likelihood term depends on that time alone,
say — you can redraw it exactly on a grid spanning the prior, with a
Metropolis-Hastings correction, and land in any mode with the right
probability. ChEES alternated with an exact move is still one Markov
chain, so the segments pool exactly as resumed segments already do.
Measured by a downstream caller on a weakly constrained transit time: total
variation from the exact marginal 0.162 → 0.019, R-hat 1.63 → 1.05, bulk
ESS 827 → 7,570, for 20% more wall clock.

**Why this is a method and not a line of your own code.** Moving chains by
hand means writing `state["u"]` and leaving the cached `log_prob` — and,
for ChEES, the cached `grad` — describing where the chain *used* to be. The
run continues, every array has the right shape, no diagnostic fires, and
the answer is wrong. `with_positions` recomputes through the kernel's
`refresh`, so a kernel that caches something beyond `{u, log_prob, grad}`
raises rather than copying it across: `refresh` is the contract that makes
a future cached quantity a loud failure instead of a quiet one.

What it validates: the shape of `u`, that the new positions are finite, and
that the target is finite at all of them (a chain whose current
log-probability is `-inf` can only escape by luck, so moving one there is
reported rather than accepted). What it leaves alone: `iteration` and
`seed`, so the next segment draws exactly the keys it would have drawn
without the move — the randomness for the move itself is yours. It returns
a new `ResumeState`; the original is untouched and still usable for
diagnostics.

### Across process boundaries

```python
res.save_state("run_state.npz")
state = anvil.load_state("run_state.npz")
res2 = anvil.run(kernel, target, resume=state, n_samples=400)
```

A plain `.npz`, **no pickle**: positions, cached log-prob and gradient, the
params (including the dense `corr` and `lrinv` as `(dim, dim)` matrices),
the iteration counter, the seed, the chain/dimension counts, and a
kernel/version tag. Everything is stored under a transparent name so a
caller can *read* the tag and refuse a mismatch rather than discover it
from a traceback. anvil checks what it can itself: a `dim` that disagrees
with the target, a `u0` whose shape disagrees with the saved chains, a
state written by a different kernel, or an internally inconsistent file
each raise a specific error naming both sides.

## Bounded parameters at their edges

A chain that reaches a bounded parameter's boundary used to stay there.
Two independent causes, both fixed:

- `log_det_jac` computed the bounded branch as `log(sig) + log1p(-sig)`,
  which is `-inf` for `|u| ≳ 18` because `mx.sigmoid(18.0)` is exactly
  `1.0` in float32. The identity `-|u| - 2·log1p(exp(-|u|))` is finite for
  every float32 `u`, and is *more* accurate well before saturation
  (−15.0000 against −15.0261 at `u = 15`). The value is unchanged
  elsewhere, so a run with no boundary chains cannot move.
- ChEES rejected a proposal flagged divergent even when the current state
  was already non-finite — vetoing the one move that rescues the chain. A
  divergence now only vetoes a proposal from a *finite* state.

Grazing transit geometries and low-signal timing offsets sit at their
bounds by construction, so with hundreds of chains a few arriving at an
edge is routine; before this, each was lost for the rest of the run,
silently, and dragged the shared step size down for everyone else.
`tests/test_boundary.py` starts chains at `u = 15` and `u = 25` and
requires them to rejoin the bulk.

## Diagnostics cost

{func}`anvil.diagnose` returns R-hat and bulk ESS from one shared pass;
prefer it to calling {func}`~anvil.diagnostics.split_rhat` and
{func}`~anvil.diagnostics.ess_bulk` separately, which repeats the rank
normalization that dominates the work. Measured at 400 draws × 2048
chains × 8 parameters: 1685 ms → 109 ms. Worth knowing because on cheap
targets the diagnostics used to cost several times the sampling run they
described.

### At large draw counts

Past a couple of million draws the diagnostics used to cost more memory
than the sampling did, and the ranking became the whole bill. Both are
fixed; measured on an M2 Max at 512 chains, against an AR(1) target:

| draws × chains × dim | before | after |
|---|---|---|
| 16,400 × 512 × 8 | 11.0 s, 11.3 GB device | **1.1 s, 3.8 GB** |
| 16,400 × 512 × 16 | 22.8 s, 22.6 GB device | **2.4 s, 3.8 GB** |
| 16,400 × 512 × 105 | ~130 s (one parameter at a time) | **17.3 s, 3.8 GB** |
| 4,000 × 512 × 8 | 0.23 s, 1.2 GB | 0.23 s, 1.2 GB |

R-hat and ESS are unchanged: against an exact float64 per-parameter
reference, max |ΔR̂| is 7×10⁻¹⁰ and max relative ΔESS is 1×10⁻⁷.

Two things were wrong. **Memory** grew as draws × chains × dim, because
`_autocov` took the FFT of every chain of every parameter at once — but
bulk ESS only ever uses the autocovariance *averaged over chains*, so that
average is now accumulated over chunks of chains and parameters are scored
in groups. Peak is set by `memory_budget` (default 2 GiB; the observed
device peak is about twice it) rather than by the problem size, so 105
parameters cost no more than 8.

**Speed** was MLX's `argsort`, and the interesting part is *why*:

```python
x = mx.array(np.random.standard_normal((2_095_105, 2)).astype("f4"))
o = np.array(mx.argsort(x, axis=0))
np.array_equal(np.sort(o[:, 0]), np.arange(len(o)))   # False
```

A strided multi-column `argsort(axis=0)` stops returning a permutation
above `1023 × 2048 = 2,095,104` rows — a tile counter, not a row counter,
and the same number at dim 2, 3, 8 and 105. A *contiguous 1-D* sort is
exact to at least 2²⁷ rows. The failure is silent: just past the limit
indices repeat, and further past it they come back as 2143289344, the bit
pattern of float32 NaN.

anvil previously guarded on `rows > 2**21`, which was wrong in both
directions — it let the corrupt multi-column sort run for rows in
(2,095,104, 2²¹], which is exactly where **512 chains × 4096 draws**
lands, and it sent every safe single-column sort above 2²¹ to a numpy
fallback 55× slower than the GPU. Ranking now goes parameter by parameter
through the 1-D sort (20 ms against numpy's 1.14 s at 8.4 M draws), which
is both correct at every size and the whole speedup.

MLX's sort is stable, so the ranks are bit-identical to
`np.argsort(kind="stable")` — verified with ties as the rule rather than
the exception (3 M draws taking 8 distinct values). The normal scores are
evaluated on the GPU in float32, except for the outermost 10⁻⁴ of each
tail, which is redone on the host in float64 because that is where the
quantile function is steep enough for float32 to lose 0.03 — those ranks
are known a priori, so only their positions come back from the device.
