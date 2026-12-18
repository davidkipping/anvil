# Evidence: which model does the data prefer?

The Bayesian evidence, Z = ∫ L(θ) p(θ) dθ, is what compares two models
fitted to the same data. Their ratio is the Bayes factor. anvil can
estimate it, as an **optional, separate calculation**. {func}`anvil.run`
and the samplers never compute it, and nothing about sampling changes
when you use it.

```python
res = anvil.smc(target)            # ln Z, and posterior draws
print(res)                         # anvil.smc: ln Z = ... (one population)
lnB = anvil.smc(round_planet).log_z - anvil.smc(oblate_planet).log_z
```

## Four estimators and a check

| call | what it does | cost | trust it when |
|---|---|---|---|
| {func}`~anvil.smc` | tempered sequential Monte Carlo from the prior | a fraction of a sampling run | it reports no stalled stages |
| {func}`~anvil.bridge_evidence` | bridge sampling on posterior draws you already have, against a Student-t or a trained flow | seconds | the posterior is close to unimodal, and the draws weight its modes correctly |
| {func}`~anvil.laplace_evidence` | Gaussian at the mode | an optimisation | as a floor only |
| {func}`~anvil.flow_evidence` | importance sampling with a trained flow ({doc}`flow`) | seconds, once a flow exists | {func}`~anvil.check_flow_evidence` raises no flags |
| {func}`~anvil.check_flow_evidence` | checks a flow's evidence against posterior draws, and says which value to quote | about {func}`~anvil.flow_evidence`'s, plus one evaluation per draw | always: this is the check |

## Which to use

- **You trained a flow and ran chains with it:**
  {func}`~anvil.check_flow_evidence` on the flow and the chains. Quote
  its `log_z +/- log_z_se`, and read its flags.
- **You have a flow but no chains run after training:**
  {func}`~anvil.flow_evidence`, and treat it as a provisional value. It
  cannot see posterior mass the flow misses; the check can, with draws.
- **No flow:** {func}`~anvil.smc`, and check that it reports no stalled
  stages. {func}`~anvil.bridge_evidence` on chains you already have is a
  quick cross-check on a near-Gaussian posterior.
- {func}`~anvil.laplace_evidence` only as a floor.

### Tempered SMC

SMC starts from draws of the prior and carries them to the posterior through
a sequence of tempered densities, p_β ∝ L^β p, as β goes from 0 to 1. Each
stage does three things:

1. **Reweight.** β rises by as much as keeps the particles' importance
   weights L^Δβ from collapsing.
2. **Resample.** Particles are resampled by those weights.
3. **Move.** Each particle takes stretch moves and differential-evolution
   moves at the new β until every coordinate has decorrelated from where
   the stage began (at most 200 sweeps).

The evidence is the product of each stage's mean weight. At β = 1 the
particles are posterior draws. The default is one population of 8,192
particles.

**How it differs from nested sampling.** Both go from prior to posterior,
but SMC never has to draw from a likelihood-constrained region. Its moves
only need a smooth density, so all of them run in one batched GPU call.

**How it differs from thermodynamic integration.** TI integrates E_β[ln L]
over β and needs a fine ladder of temperatures. SMC multiplies the ratios
between neighbouring temperatures, so it can take a few large, adaptive
steps.

**Mode masses come from the weights.** They are settled while the modes
still overlap at small β, not by chains crossing between modes. This is
why SMC is the tool for posteriors MCMC cannot certify.

### When SMC is biased: particles that stop moving

On a narrow, curved posterior, late in the run, few moves are accepted.
The particles stay close to where resampling left them, the part of the
posterior they have not reached is under-counted, and ln Z comes out low.
Nothing in the estimate itself shows it, and more particles do not cure
it. On a 2,000-point version of the oblate fit below, with no oblateness
in the data, against a reference of 16934.13:

| particles | ln Z − reference | stages flagged |
|---|---|---|
| 2,048 | −0.30 | 9 of 25 |
| 4,096 | −0.17 | — |
| 8,192 | −0.21 | — |

In the flagged stages fewer than 5% of moves were accepted, and the
particles were still correlated above 0.95 with where the stage began
after 200 sweeps. Gradient moves did not help: ChEES-HMC from the same
particles at β = 1 had not finished warming up after 17 minutes, longer
than a whole SMC run.

`smc` counts such stages, in `SMCResult.stalled`, and warns when there are
any. A stage is flagged when it ends with some coordinate still correlated
above 0.9 with the stage's start and fewer than 5% of its moves accepted.
The acceptance test is what spares multimodal
posteriors: a coordinate that tells modes apart stays correlated however
well particles move within their modes. The flag detects the symptom, not
the bias itself: on a thin parabolic ridge in the test suite (6 dimensions,
2,048 particles) it fired in 6 or 7 of 13 stages on every one of 5 seeds,
yet ln Z came out unbiased there (−0.01 ± 0.04 nats over the 5 seeds); a
ridge four times wider was never flagged (−0.02 ± 0.03). On the oblate fit
above, the same symptom came with a bias of 0.17–0.30. Both thresholds cut
a continuous failure, so a run just on the other side of them is not much
safer; `SMCResult.unsettled` counts the stages that used all their moves
still correlated, whatever their acceptance.

What to do with a warning:

- **Treat ln Z as good to a few tenths of a nat.** A Bayes factor of
  several nats is still decided. One within about half a nat of zero is
  not.
- **Straighten the posterior if you can.** Stretch and DE moves are
  affine-invariant, so correlations cost nothing; curvature is what stops
  them. A parameterisation in which the ridge is closer to straight helps
  every sampler.

A run without the warning is not proof of accuracy, only the absence of
the one failure anvil can detect.

**Groups and an error bar.** `n_groups=G` splits the particles into G
independent groups, run in the same batched calls, and gives a standard
error from their spread (err/se follows a t distribution with G − 1
degrees of freedom). Each group must be large enough by itself: smaller
groups are each more biased, and their spread cannot show a bias they
share. On the full oblate fit below, four groups of 4,096 came out 0.3 to
0.5 nats low, with an error bar that did not cover it. `smc` warns when its groups disagree
by more than 0.5 nats, but groups that agree can all be too small.

### Bridge sampling

{func}`~anvil.bridge_evidence` takes posterior draws and returns ln Z by
Meng and Wong's optimal bridge between them and a Student-t fitted to half
the draws, then again with the halves swapped, and averages the two. The
average was 15–25% more accurate than one fold on a Gaussian posterior,
and its error bar adds the spread between the folds to the formula's
(calibrated: rms of error / error bar 0.8–1.0 over 80 seeds, 500 to
20,000 draws). The draws can be:

- a {class}`~anvil.Results`, whose autocorrelation the error bar accounts
  for;
- an {class}`~anvil.SMCResult`;
- an array of draws.

It is exact on near-Gaussian posteriors and takes seconds. Two limits:

- **It knows only the mode weights its draws have.** Given ChEES chains
  that did not mix between modes, it returns a wrong ln Z with a small
  error bar.
- **It warns when the Student-t proposal overlaps the posterior poorly.**
  On the oblate transit fit it did.

`proposal=flow` bridges against a trained flow instead of a Student-t, in
one fold over all the draws. On a curved posterior the flow overlaps the
draws far better. Use draws the flow was not trained on, such as the
chains of a run after training: a flow scores slightly high at the very
points it was fitted to.

### Checking a flow's evidence

{func}`~anvil.flow_evidence` has one blind spot that matters. **Where the
flow puts too little density, ln Z comes out low with an error bar that
does not show it**, often at an importance efficiency that looks healthy.
On a 15-parameter planet+moon fit, the flow put 1% of the evidence where
the chains put 10-12%, and `flow_evidence` returned ln Z 0.26-0.40 nats
below the bridge estimates, with an error bar of 0.10.

{func}`~anvil.check_flow_evidence` takes the flow, the target and posterior
draws (best: the chains of a run after training), and computes three
estimates:

- **forward**: importance sampling from the flow, as `flow_evidence`. Low
  when the flow misses mass.
- **reverse**: 1/Z from the draws, with the flow at temperature 0.8 as
  the normalised reference (Gelfand and Dey's estimator, the "learned
  harmonic mean"). High when the flow is too broad.
- **bridge**: Meng and Wong's optimal bridge between the flow draws and
  the draws. It uses both sides, so it is much less sensitive to a flow
  that misses mass.

It raises a flag, with the reason, for each of these:

- forward importance efficiency below 0.01;
- forward and bridge more than max(0.1, 3 bridge standard errors) apart,
  or reverse and bridge more than max(0.15, 3);
- the draws' largest split R-hat above 1.05, or SMC particles from a run
  that stalled;
- a region's share of the evidence by forward importance sampling
  differing from its share of the draws: a scan of the lowest and highest
  20% of every coordinate (5 sigma and 0.03 apart), and any regions you
  name with `regions=`, a function of the model values returning a label
  per row (4 sigma and 0.02).

**What to quote.** `log_z` is the bridge estimate. With no flags, its
error is the bridge's own. With flags, the error is the larger of that
and the spread of the three estimates (largest minus smallest), an upper
bound rather than a calibrated error bar, and the forward value should
not be quoted. Unconverged draws are flagged, and so are chains too
short, or too few, for R-hat to be computed.

Reported but not flagged: the Pareto k of both the forward and the
reverse weights, and how much thinner the flow is than the posterior at
the draws (KL(p‖q), and the share of draws where the flow is 10x and 100x
too thin). None of them told good flows from bad ones. On good flows the
forward k reached 0.79 and the reverse k 0.99, against PSIS's usual
limit of 0.7.

**Measured.** Three targets with a
closed-form ln Z: the 2-d banana, a 6-d banana (the banana times four
correlated Gaussians), and a 4-d mixture of two Gaussians weighted
0.7/0.3. Each was checked against 20,000 exact posterior draws
independent of the training draws, except "good, chains". Five seeds per
row. Flows were fitted to:

- *good*: 40,000 exact draws;
- *good, chains*: the same flow, checked against ensemble chains run in
  its coordinates (256 walkers, 400 draws thinned 5);
- *good, small*: 4,000 exact draws;
- *missing*: the 40,000 draws without the top 20% of one coordinate;
- *narrow*: the 40,000 draws shrunk 40% toward their mean.

| flow | target | forward − truth | bridge − truth | forward efficiency | forward k | flagged |
|---|---|---|---|---|---|---|
| good | banana | ±0.000 | −0.0004 to +0.0004 | 0.98–0.99 | 0.11–0.52 | 0/5 |
| good | 6-d banana | ±0.000 | −0.0003 to +0.0003 | 0.90–0.97 | 0.28–0.46 | 0/5 |
| good | mixture | −0.001 to 0.000 | −0.0006 to +0.0002 | 0.96–0.98 | 0.21–0.41 | 0/5 |
| good, chains | banana | ±0.000 | −0.0003 to +0.0003 | 0.98–0.99 | 0.11–0.52 | 0/5 |
| good, chains | 6-d banana | ±0.000 | −0.0003 to +0.0001 | 0.90–0.97 | 0.28–0.46 | 0/5 |
| good, chains | mixture | −0.001 to 0.000 | −0.0006 to +0.0003 | 0.96–0.98 | 0.21–0.41 | 0/5 |
| good, small | banana | −0.001 to +0.001 | −0.0002 to +0.0005 | 0.81–0.98 | 0.13–0.79 | 0/5 |
| good, small | 6-d banana | −0.002 to +0.005 | −0.0012 to +0.0013 | 0.06–0.55 | 0.46–0.58 | 0/5 |
| good, small | mixture | −0.002 to +0.002 | −0.0010 to +0.0011 | 0.67–0.84 | 0.40–0.47 | 0/5 |
| missing | banana | −0.202 to −0.174 | −0.0040 to +0.0030 | 0.007–0.35 | 0.84–1.02 | 5/5 |
| missing | 6-d banana | −0.186 to −0.147 | −0.0066 to +0.0011 | 0.007–0.31 | 0.82–0.96 | 5/5 |
| missing | mixture | −0.184 to −0.150 | −0.0054 to +0.0049 | 0.005–0.11 | 0.82–0.96 | 5/5 |
| narrow | banana | −2.96 to +0.43 | −0.026 to +0.100 | < 0.0001 | 1.28–1.47 | 5/5 |
| narrow | 6-d banana | −3.31 to +0.80 | −0.084 to +0.032 | < 0.0001 | 1.30–1.55 | 5/5 |
| narrow | mixture | −0.146 to −0.015 | −0.0034 to +0.0023 | 0.001–0.004 | 0.72–0.85 | 5/5 |

- **Good flows.** None of the 45 good flows was flagged. Their bridge
  error bars held: rms error over error bar 0.9, largest 2.2.
- **Missing flows.** These were caught by the gap between forward and
  bridge (15 of 15) and by the scan (14 of 15). The forward estimate was
  0.15-0.20 nats low, at efficiencies up to 0.35, where `flow_evidence`
  alone would not have warned.
- **Narrow flows.** These were caught by the efficiency in every case.
- **The quoted value.** The bridge was within 0.10 nats of the truth in
  all 30 broken cases, and the quoted error covered the truth in every
  one.

The 2-d banana is the one in `tests/test_evidence_check.py`. Two notes:

- **The thresholds come from an outside study.** A planet+moon study
  (16 cases with known ln Z, fitted to a real moon posterior) chose the
  values above. This study kept them, except that it also flagged a
  reverse k of 0.7 or more; here that flag fired only on good flows
  (three of the small-sample mixture flows).
- **The thresholds are not universal.** They were set on a few families
  of targets.

**What the check cannot see.** Posterior mass that neither the flow nor
the draws reached. Only exploration from the prior addresses that, which
is what training from the prior ({func}`anvil.flow.train`) and SMC are
for. Bridge and reverse also rely on the draws, which is why unconverged
chains are flagged.

### Laplace

{func}`~anvil.laplace_evidence` places a Gaussian at the mode of the
posterior in u, using {func}`anvil.optimize` with `objective="density"`.
On a spherical transit fit it was 2.4 nats low, so it is a floor, not an
answer.

## What ln Z includes

- **The priors declared on each {class}`~anvil.ParamSpec`, normalised.** A
  proper prior is required; an unbounded parameter needs an explicit prior.
- **The likelihood's constants, only if declared.** A
  {class}`~anvil.precision.ChunkedGaussianLogLike` keeps them out of its
  graph. Pass them as
  `TransformedLogDensity(..., model_log_norm=lik.log_offset_const + lik.log_norm_const)`.
  Without that, ln Z is offset by a constant. The constant cancels between
  models fitted to the same data with the same likelihood, which is the
  usual comparison.
- **Anything written into `model_log_prob`.** A prior or penalty written
  there is part of the likelihood as far as anvil can tell, and is not
  normalised. Elome's eccentric targets fold a constraint penalty in this
  way.

The float32 error in log L is reported, not corrected: `res.precision`, at
a few posterior draws, when the target has a float64 path. On the transit
fits below it was under 0.01 nats.

## Measured: a round planet against an oblate one

`benchmarks/evidence_elome.py` fits two models to one simulated Elome light
curve: 10,000 points, hybrid4 limb darkening. The spherical model has 8
parameters. The oblate model adds the oblateness as
(√f cos 2θ, √f sin 2θ) on a disc, which is uniform in f and θ, and is the
spherical model at f = 0.

With no oblateness in the data:

| model | reference ln Z | how the reference was found | default `smc` |
|---|---|---|---|
| spherical | 84874.36 | five SMC runs at 2,048 and 8,192 particles, within about 0.1 of each other | 84874.34, 77 s, none flagged |
| oblate | 84871.8 ± 0.1 | an integral over the oblateness disc of 8-parameter evidences: best fit and Gaussian volume at 20,160 points, corrected by SMC at 40 of them | not measured at full size; see the 2,000-point table above |

The reference Bayes factor is ln B(spherical / oblate) = +2.55 ± 0.1:
with no oblateness in the data, the simpler model is preferred, by about
13 to 1. With f = 0.1 injected, the oblate model wins by about 195 nats,
and an error of a few tenths changes nothing.

Cost on the spherical fit: 77 s for `smc`, against 609 s for a 500 + 500
ChEES run of 512 chains on the same target.
