"""Bayesian evidence (marginal likelihood), as an optional calculation.

Nothing here runs unless called: :func:`anvil.run` and the samplers never
compute an evidence. Four estimators and a check:

* :func:`smc` -- tempered sequential Monte Carlo. Particles drawn from the
  prior are carried to the posterior through L^beta, reweighted, resampled
  and moved at each step; the product of the mean weights is Z. Mode masses
  come from the weights rather than from chains crossing between modes, so
  it holds on posteriors MCMC cannot certify. Its particles are posterior
  draws.
* :func:`bridge_evidence` -- Meng and Wong's optimal bridge between a set of
  posterior draws and a Student-t fitted to half of them, or a trained
  flow (``proposal=flow``). Seconds, and exact on near-Gaussian
  posteriors, but it knows only the mode weights its draws have.
* :func:`laplace_evidence` -- the Gaussian approximation at the mode. A
  floor, not an answer.
* :func:`flow_evidence` -- importance sampling with a trained normalizing
  flow (:mod:`anvil.flow`) as the proposal. The most accurate of these on
  curved posteriors, when the flow is good; low, with an error bar that
  does not show it, where the flow misses posterior mass.
* :func:`check_flow_evidence` -- checks a flow's evidence against
  posterior draws (forward and reverse importance sampling, the flow
  bridge, each region's share of the evidence) and says which value to
  quote, with what error.

Measured on Elome transit fits (10,000 points, hybrid4 limb darkening;
docs/evidence.md has the tables):

* Spherical: SMC at its defaults matched the reference ln Z to 0.02 nats in
  77 s, against 609 s for a 500 + 500 ChEES run of 512 chains.
* Oblate, with no oblateness in the data (a 2,000-point version): SMC was
  0.17-0.30 nats low at every population size tried (2,048 to 8,192),
  because its moves stop being accepted on the narrow curved posterior.
  It flags the stages where that happens (``SMCResult.stalled``) and
  warns.
* Laplace was 2.4 nats low on the spherical fit.

What ln Z includes: the priors declared on each ParamSpec, normalised (a
proper prior is required), and the likelihood's ``model_log_norm``. A
likelihood whose constants were not declared there (``ChunkedGaussianLogLike``
keeps them out of its graph) gives ln Z up to that constant -- which
cancels between models fitted to the same data with the same likelihood.
A penalty or prior written into ``model_log_prob`` itself is part of the
likelihood as far as anvil can tell, and is not normalised.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from .compile import CompiledOrEager
from .kernels.ensemble import DEMove, StretchMove
from .logdensity import LogDensity
from .metadata import describe_target, record
from .rng import KeyStream
from .transforms import TransformedLogDensity

#: stretch-move scale (Goodman & Weare's a)
_STRETCH_A = 2.0
#: sd of the groups' ln Z above which smc warns that groups are too small
_GROUP_SPREAD_WARN = 0.5
#: a stage that ends with a coordinate still correlated above _STALL_RHO
#: with the stage's start, having accepted fewer than _STALL_ACCEPT of its
#: moves, has stalled -- however it ended: at max_moves, on the plateau
#: test, or on the acceptance count. Both conditions: a coordinate that
#: tells modes apart stays correlated however well particles move within
#: their modes, which the acceptance rate tells apart
_STALL_RHO = 0.9
_STALL_ACCEPT = 0.05
#: max_rows=None: first block size, and the per-block time under which it
#: doubles (a block of seconds is what macOS kills as "Impacting
#: Interactivity"; doubling from under 0.1 s stays far from that)
_BLOCK0 = 1024
_BLOCK_FAST = 0.1
#: log L at or below this is a failed evaluation, as for the samplers
#: (``kernels.chees``, ``diagnostics.lost_chains``): weight 0 at any beta
_FAILURE_FLOOR = -1e29
#: proposal-side ESS, as a fraction of the proposal draws, below which
#: bridge sampling warns
_BRIDGE_MIN_ESS = 0.01


def _require_proper(target) -> None:
    if not isinstance(target, TransformedLogDensity):
        raise ValueError(
            f"the evidence needs a TransformedLogDensity, whose priors are "
            f"declared and normalised; got {type(target).__name__}")
    if not target.is_proper:
        bad = [s.name for s, p in zip(target.transform.specs,
                                      target.transform.priors) if not p.is_proper]
        raise ValueError(
            f"the evidence is undefined under an improper prior: give {bad} "
            f"a finite box or an explicit prior")


def _logsumexp(a: np.ndarray) -> float:
    m = np.max(a)
    if not np.isfinite(m):
        return -math.inf
    return float(m + math.log(np.sum(np.exp(a - m))))


def _logmeanexp(a: np.ndarray) -> float:
    return _logsumexp(a) - math.log(np.size(a))


# -- tempering ---------------------------------------------------------------

class TemperedLogDensity(LogDensity):
    """``beta * log L(v) + log p(v) + log|dv/du|`` for a TransformedLogDensity:
    the power posterior that tempering moves through. ``beta = 1`` is the
    target's own ``log_prob``; ``beta = 0`` the prior, as a density in u.

    ``beta`` may be changed between calls to :func:`anvil.run`, which
    retraces the kernel for it. A non-finite log-likelihood counts as
    ``-inf`` for every ``beta > 0`` (at ``beta = 0`` the point is
    excluded rather than given ``0 * inf``)."""

    def __init__(self, target: TransformedLogDensity, beta: float = 1.0):
        self.target = target
        self.beta = float(beta)
        self.dim = target.dim
        self.supports_grad = target.supports_grad

    def log_prob(self, u: mx.array) -> mx.array:
        ll, rest = _split(self.target, u)
        return mx.where(mx.isfinite(ll), self.beta * ll, -mx.inf) + rest


def _split(target: TransformedLogDensity, u: mx.array):
    """(log L, log prior + log|dv/du|) from a single map to model space.
    A failed evaluation -- non-finite, or a sentinel at or below
    ``_FAILURE_FLOOR`` -- is -inf: a finite sentinel times a tiny beta
    would otherwise weigh as much as a real likelihood."""
    tr = target.transform
    v = tr.to_model(u)
    ll = target.model_log_prob(v)
    rest = tr.log_det_jac(u)
    if tr.has_prior_terms:
        rest = rest + tr.log_prior(v)
    return mx.where(mx.isfinite(ll) & (ll > _FAILURE_FLOOR), ll, -mx.inf), rest


# -- SMC ---------------------------------------------------------------------

@dataclass
class SMCResult:
    """What :func:`smc` found.

    ``log_z`` is the log evidence. With ``n_groups > 1``, ``log_z_se`` is
    its standard error from the spread of ``log_z_groups`` (independent
    particle groups run in the same batched calls); with few groups it is
    itself uncertain: err/se follows a t distribution with n_groups - 1
    degrees of freedom. With one population (the default) it is NaN.

    ``ancestors`` gives, per particle, the index of the particle it was
    resampled from at the last stage: copies of one ancestor are not
    independent draws, which :func:`bridge_evidence` takes into account.

    ``stalled`` counts the stages that ended with some coordinate still
    correlated above 0.9 with the stage's start and fewer than 5% of moves
    accepted: particles that stopped exploring, which
    biases ln Z low. Both thresholds cut a continuous failure, so a run just
    on the other side of them is not much safer. ``unsettled`` counts the
    stages that used all of ``max_moves`` with a coordinate still correlated
    above 0.9, whatever their acceptance: the same symptom without the low
    acceptance, which is also what a coordinate that tells modes apart
    shows, so it is reported but not warned about.

    ``u`` holds the final particles in sampling space, equal-weight
    posterior draws, ``(n_particles, dim)``; ``model`` and ``physical`` the
    same in model and reporting units.

    ``betas``, ``moves`` and ``accept`` record the path per stage;
    ``n_evals`` counts likelihood evaluations (rows). ``precision`` is the
    float32 error of log L at a few posterior draws against the target's
    float64 path, when it has one: report-only, not applied.
    """

    log_z: float
    log_z_se: float
    log_z_groups: np.ndarray
    names: list[str]
    u: np.ndarray
    model: np.ndarray
    physical: np.ndarray
    log_likelihood: np.ndarray
    betas: list[np.ndarray]
    moves: list[int]
    accept: list[float]
    decorrelation: list[float]
    n_evals: int
    wall_time: float
    precision: dict | None = None
    stalled: int = 0
    ancestors: np.ndarray | None = None
    unsettled: int = 0
    #: The record of how it was made (versions, machine, date, every
    #: argument of the :func:`smc` call, the target; see :mod:`anvil.metadata`).
    metadata: dict = field(default_factory=dict)

    def save(self, path) -> None:
        """Write to ``path`` (``.npz``, no pickle): the particles (``u``,
        ``model``, ``physical``, ``log_likelihood``, ``ancestors``), the
        per-group ``log_z_groups`` and per-stage ``betas``, and a JSON
        ``summary`` (ln Z, its error, the stage path and flags) and
        ``metadata``. :meth:`load` reads it back."""
        from .engine import _savez
        from .metadata import dumps
        summary = {k: getattr(self, k) for k in (
            "log_z", "log_z_se", "names", "moves", "accept", "decorrelation", "n_evals",
            "wall_time", "precision", "stalled", "unsettled")}
        out = {"summary": np.array(dumps(summary)), "metadata": np.array(dumps(self.metadata)),
               "u": self.u, "model": self.model, "physical": self.physical,
               "log_likelihood": self.log_likelihood,
               "log_z_groups": np.asarray(self.log_z_groups),
               "betas": np.array([np.asarray(b, dtype=np.float64) for b in self.betas])}
        if self.ancestors is not None:
            out["ancestors"] = self.ancestors
        _savez(path, out)

    @classmethod
    def load(cls, path) -> "SMCResult":
        """Read a result written by :meth:`save`."""
        import os

        from .metadata import loads
        with np.load(os.fspath(path), allow_pickle=False) as z:
            if "summary" not in z.files or "log_z_groups" not in z.files:
                raise ValueError(f"{os.fspath(path)} is not an SMCResult written by save")
            s = loads(str(z["summary"]))
            return cls(
                log_z=float(s["log_z"]), log_z_se=float(s["log_z_se"]),
                log_z_groups=z["log_z_groups"], names=s["names"], u=z["u"],
                model=z["model"], physical=z["physical"],
                log_likelihood=z["log_likelihood"], betas=list(z["betas"]),
                moves=s["moves"], accept=s["accept"], decorrelation=s["decorrelation"],
                n_evals=s["n_evals"], wall_time=s["wall_time"], precision=s["precision"],
                stalled=s["stalled"], unsettled=s["unsettled"],
                ancestors=z["ancestors"] if "ancestors" in z.files else None,
                metadata=loads(str(z["metadata"])))

    @property
    def n_stages(self) -> int:
        return len(self.moves)

    def __str__(self) -> str:
        G = len(self.log_z_groups)
        if G > 1:
            head = (f"anvil.smc: ln Z = {self.log_z:.4f} +/- {self.log_z_se:.4f} "
                    f"({G} independent groups)")
        else:
            head = f"anvil.smc: ln Z = {self.log_z:.4f} (one population)"
        lines = [head]
        if self.stalled:
            lines.append(f"  {self.stalled} of {self.n_stages} stages ended without "
                         f"the particles decorrelating: ln Z is likely low")
        elif self.unsettled:
            lines.append(f"  {self.unsettled} of {self.n_stages} stages used every move "
                         f"with a coordinate still correlated above 0.9, though with "
                         f"moves still being accepted (mode labels do this)")
        lines.append(f"  {self.u.shape[0]} particles, {self.n_stages} stages, "
                     f"{sum(self.moves)} moves, {self.n_evals:,} likelihood "
                     f"evaluations, {self.wall_time:.1f} s")
        if self.precision is not None:
            lines.append(f"  float32 log L error at {self.precision['n']} "
                         f"posterior draws: {self.precision['mean']:+.2e} "
                         f"+/- {self.precision['sd']:.2e}")
        return "\n".join(lines)


class _Sweep:
    """Red-black sweeps of stretch or DE moves (the ensemble sampler's
    :class:`StretchMove` and :class:`DEMove`) for G independent groups of
    2K particles. A walker's partner comes from the other half of its own
    group, never another group's, so the groups stay independent. Proposals
    are evaluated in blocks of at most ``max_rows`` rows, each its own GPU
    command: one command over thousands of expensive light curves ran long
    enough for macOS to kill it ("Impacting Interactivity"); with
    ``max_rows=None`` the block grows from 1024 while blocks stay fast.
    ``beta`` is an argument throughout, so nothing is retraced as it
    changes."""

    def __init__(self, target, G, K, d, a, max_rows, compile_step):
        self.G, self.K, self.d = G, K, d
        # the ensemble sampler's own proposals, applied group by group
        self.stretch, self.de = StretchMove(a), DEMove()
        self.evaluate = CompiledOrEager(lambda u: _split(target, u),
                                        name="the SMC likelihood",
                                        enabled=compile_step)
        # max_rows=None: start at _BLOCK0 and double while every block of a
        # call finishes inside _BLOCK_FAST seconds, so a cheap likelihood is
        # not split into many small commands; a given max_rows is fixed
        self.auto = max_rows is None
        self.block = _BLOCK0 if self.auto else int(max_rows)

        def propose(move):
            def f(keys, S, C):
                out = [move.propose(keys[g], S[g], C[g]) for g in range(G)]
                return mx.stack([o[0] for o in out]), mx.stack([o[1] for o in out])
            return CompiledOrEager(f, name="the SMC proposal", enabled=compile_step)
        self.propose = {False: propose(self.stretch), True: propose(self.de)}

        def accept(key, log_q, beta, ll_y, r_y, LLs, Rs, Y, S):
            log_ratio = log_q + beta * ll_y + r_y - (beta * LLs + Rs)
            ok = ((mx.log(mx.random.uniform(shape=LLs.shape, key=key)) < log_ratio)
                  & mx.all(mx.isfinite(Y), axis=-1) & mx.isfinite(ll_y))
            return (mx.where(ok[..., None], Y, S), mx.where(ok, ll_y, LLs),
                    mx.where(ok, r_y, Rs), ok)
        self.accept = CompiledOrEager(accept, name="the SMC acceptance",
                                      enabled=compile_step)

    def values(self, u: mx.array):
        """(log L, rest) at every row of u, block by block."""
        n = u.shape[0]
        b = min(self.block, n)
        lls, rs = [], []
        slowest = 0.0
        for s in range(0, n, b):
            ub = u[s:s + b]
            m = ub.shape[0]
            if m < b:       # one block shape, so one compiled trace
                ub = mx.concatenate([ub, mx.repeat(ub[:1], b - m, axis=0)], axis=0)
            t0 = time.perf_counter()
            ll, r = self.evaluate(ub)
            mx.eval(ll, r)
            slowest = max(slowest, time.perf_counter() - t0)
            lls.append(ll[:m])
            rs.append(r[:m])
        if self.auto and b == self.block and self.block < n and slowest < _BLOCK_FAST:
            self.block *= 2
        return mx.concatenate(lls), mx.concatenate(rs)

    def _half(self, key, S, LLs, Rs, C, beta, de):
        G, K, d = self.G, self.K, self.d
        ks = mx.random.split(key, G + 1)
        Y, log_q = self.propose[de](ks[:G], S, C)
        ll_y, r_y = self.values(Y.reshape(G * K, d))
        out = self.accept(ks[G], log_q, beta, ll_y.reshape(G, K), r_y.reshape(G, K),
                          LLs, Rs, Y, S)
        mx.eval(*out)
        return out

    def __call__(self, key, U, LL, R, beta, de=False):
        K = self.K
        k = mx.random.split(key, 2)
        A, LA, RA, okA = self._half(k[0], U[:, :K], LL[:, :K], R[:, :K], U[:, K:], beta, de)
        B, LB, RB, okB = self._half(k[1], U[:, K:], LL[:, K:], R[:, K:], A, beta, de)
        acc = (mx.sum(okA, axis=1) + mx.sum(okB, axis=1)) / (2.0 * K)
        return (mx.concatenate([A, B], axis=1), mx.concatenate([LA, LB], axis=1),
                mx.concatenate([RA, RB], axis=1), acc)


def _next_beta(ll: np.ndarray, beta: float, ess: float) -> float:
    """The largest increment whose weights L^dbeta keep an ESS of ``ess``
    of the particles with a finite likelihood. Failed particles get weight
    0 at any increment, so they cannot count against it: the first step
    drops them however many there are."""
    fin = np.isfinite(ll)
    llf = ll[fin]

    def frac(db):
        lw = db * llf
        w = np.exp(lw - lw.max())
        return w.sum() ** 2 / (w * w).sum() / w.size

    hi = 1.0 - beta
    if frac(hi) >= ess:
        return hi
    lo = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if frac(mid) >= ess:
            lo = mid
        else:
            hi = mid
    if lo == 0.0:
        raise RuntimeError(
            f"cannot raise beta from {beta:.3g}: log L spans "
            f"{np.ptp(llf):.3g} among the particles, more than any step "
            f"down to {2.0 ** -60 * (1 - beta):.1e} keeps an ESS of {ess}; "
            f"a failed evaluation reported as a large finite value?")
    return lo


def _settled(hist: list[np.ndarray], target: float) -> bool:
    """Whether every group and coordinate has decorrelated from the start of
    the stage: correlation below ``target``, or no longer falling -- the
    drop over the last half of the sweeps under a quarter of the drop over
    the quarter before. A coordinate that tells modes apart keeps the
    correlation between modes, which no number of moves removes; the
    plateau test stops there instead of running to ``max_moves``."""
    k = len(hist)
    r_k, r_h, r_q = hist[k - 1], hist[k // 2 - 1], hist[k // 4 - 1]
    ok = r_k < target
    if k >= 16:
        ok |= (r_h - r_k) < 0.25 * (r_q - r_h)
    return bool(ok.all())


def _systematic(logw: np.ndarray, rng) -> np.ndarray:
    m = logw.max()
    w = np.exp(logw - m)
    c = np.cumsum(w / w.sum())
    n = w.size
    return np.minimum(np.searchsorted(c, (rng.uniform() + np.arange(n)) / n), n - 1)


def smc(target: TransformedLogDensity, n_particles: int = 8192, *,
        n_groups: int = 1, ess: float = 0.5, decorrelation: float | None = 0.1,
        de_fraction: float = 0.5, accepts_per_stage: float = 10.0,
        min_moves: int = 8, max_moves: int = 200, max_stages: int = 1000,
        n_probe: int = 32, max_rows: int | None = None,
        seed: int = 0, compile_step: bool = True, progress: bool = False,
        callback=None) -> SMCResult:
    """Evidence and posterior draws by tempered sequential Monte Carlo.

    ``n_particles`` particles start as prior draws. At each stage the
    population raises its ``beta`` as far as keeps the effective sample size
    of the new weights at ``ess`` of its size, adds the log mean weight to
    ln Z, resamples, and moves every particle at the new ``beta``. A move is
    a stretch move or, a ``de_fraction`` of the time, a differential-evolution
    move (the larger jumps that keep a broad, curved posterior mixing late in
    the run, where stretch moves stall). A stage's moves stop when every
    coordinate has decorrelated from the start of the stage -- correlation
    below ``decorrelation``, or no longer falling -- after at least
    ``min_moves`` and at most ``max_moves`` sweeps. ``decorrelation=None``
    instead stops after about ``accepts_per_stage`` accepted moves per
    particle.

    **ln Z is biased low when the particles stop moving.** Late in the run,
    on a narrow curved posterior, stretch and DE moves are rarely accepted;
    particles stay near where resampling left them and the part of the
    posterior they have not reached is under-counted. More particles do not
    fix it: on an oblate transit fit with no oblateness in the data, 8,192
    particles came out 0.21 nats low and 4,096 0.17 low. What does show it
    is the stage that ends with the particles still correlated with where
    it began and few moves accepted; ``smc`` counts those
    (``SMCResult.stalled``) and warns when there are any. A run without the
    warning is no proof of accuracy, but a run with it should not be trusted
    to better than a few tenths of a nat.

    ``n_groups > 1`` splits the particles into independent groups, each with
    its own schedule, evaluated in the same batched calls, and gives a
    standard error from their spread. Each group must be large enough by
    itself: smaller groups are each more biased, and their spread cannot
    show a bias they share. A warning fires when groups disagree by more
    than 0.5 nats, but agreement does not prove they are large enough.

    Needs a proper prior. Uses only log-likelihood values, no gradients.
    Proposals are evaluated in blocks of ``max_rows`` rows; the default,
    None, starts at 1024 and doubles while each block takes under 0.1 s,
    which only changes how the work is batched. Give a number to fix it --
    for a likelihood so expensive that one block of 1024 runs for seconds.
    ``n_probe`` posterior draws are re-evaluated on the float64 path, when
    the target has one, to report float32's error in log L.
    ``compile_step=False`` evaluates the target uncompiled, for one that
    leaves MLX inside ``log_prob``.
    ``progress``/``callback`` as in :func:`anvil.run`; the callback gets
    ``("smc", stage, info)``.
    """
    _args = dict(locals())
    _require_proper(target)
    t0 = time.perf_counter()
    G = int(n_groups)
    if G < 1 or n_particles % (2 * G):
        raise ValueError("n_particles must be a positive multiple of 2 * n_groups")
    n_g = n_particles // G
    K = n_g // 2
    d = target.dim
    if K < d:
        raise ValueError(f"{n_g} particles per group cannot span {d} dimensions "
                         f"with stretch moves; use more particles or fewer groups")
    rng = np.random.default_rng(seed)
    keys = KeyStream(seed)

    U = np.array(target.transform.sample_prior(n_particles, rng),
                 dtype=np.float32).reshape(G, n_g, d)
    step = _Sweep(target, G, K, d, _STRETCH_A, max_rows, compile_step)
    ll0, r0 = step.values(mx.array(U.reshape(-1, d)))
    LL = np.array(ll0, dtype=np.float64).reshape(G, n_g)
    R = np.array(r0, dtype=np.float64).reshape(G, n_g)
    if not np.isfinite(LL).any(axis=1).all():
        raise RuntimeError("the likelihood is not finite at any prior draw of "
                           "some group; nothing to temper from")

    beta = np.zeros(G)
    log_z = np.zeros(G)
    anc = np.arange(n_particles).reshape(G, n_g)
    betas, moves, accepts, decorr = [], [], [], []
    stalled, unsettled, stalled_moves = 0, 0, []
    n_evals = n_particles
    acc_prev = 0.25
    it = 0

    while (beta < 1.0).any():
        if len(moves) >= max_stages:
            raise RuntimeError(f"no convergence to beta = 1 in {max_stages} "
                               f"stages (reached {beta.min():.3g})")
        for g in np.flatnonzero(beta < 1.0):
            db = _next_beta(LL[g], beta[g], ess)
            logw = np.where(np.isfinite(LL[g]), db * LL[g], -np.inf)
            log_z[g] += _logmeanexp(logw)
            beta[g] = 1.0 if beta[g] + db >= 1.0 - 1e-12 else beta[g] + db
            # systematic resampling returns ancestors in order, so a mode's
            # copies sit together; shuffled, the red-black halves each hold a
            # share of every mode and a walker's partners come from its own
            idx = rng.permutation(_systematic(logw, rng))
            U[g], LL[g], R[g] = U[g][idx], LL[g][idx], R[g][idx]
            anc[g] = g * n_g + idx
        betas.append(beta.copy())

        Ud, LLd, Rd = mx.array(U), mx.array(LL.astype(np.float32)), mx.array(R.astype(np.float32))
        bd = mx.array(beta.astype(np.float32))[:, None]
        acc_sum = mx.zeros((G,))
        if decorrelation is None:
            M_fixed = int(min(max_moves, max(1, math.ceil(accepts_per_stage / max(acc_prev, 0.01)))))
        a0 = Ud - mx.mean(Ud, axis=1, keepdims=True)
        n0 = mx.sqrt(mx.sum(a0 * a0, axis=1))
        hist = []
        M = 0
        while True:
            de = bool(rng.uniform() < de_fraction)
            Ud, LLd, Rd, acc = step(keys.key(it), Ud, LLd, Rd, bd, de)
            acc_sum = acc_sum + acc
            b = Ud - mx.mean(Ud, axis=1, keepdims=True)
            rho = mx.sum(a0 * b, axis=1) / (n0 * mx.sqrt(mx.sum(b * b, axis=1)))
            mx.eval(acc_sum, rho)
            hist.append(np.nan_to_num(np.array(rho, dtype=np.float64), nan=1.0))
            it += 1
            M += 1
            if M >= max_moves:
                break
            if decorrelation is None:
                if M >= M_fixed:
                    break
            elif M >= min_moves and M % 4 == 0 and _settled(hist, decorrelation):
                break
        decorr.append(float(hist[-1].max()))
        U = np.array(Ud)
        LL = np.array(LLd, dtype=np.float64)
        R = np.array(Rd, dtype=np.float64)
        acc_prev = float(np.array(acc_sum).mean()) / M
        if decorr[-1] > _STALL_RHO and acc_prev < _STALL_ACCEPT:
            stalled += 1
            stalled_moves.append(M)
        if M >= max_moves and decorr[-1] > _STALL_RHO:
            unsettled += 1
        moves.append(M)
        accepts.append(acc_prev)
        n_evals += n_particles * M

        if progress or callback is not None:
            info = {"beta_min": float(beta.min()), "moves": M,
                    "accept": acc_prev, "decorrelation": hist[-1],
                    "elapsed": time.perf_counter() - t0}
            if progress:
                print(f"[smc] stage {len(moves)}: beta {beta.min():.3e}, "
                      f"{M} moves, accept {acc_prev:.2f}", flush=True)
            if callback is not None:
                callback("smc", len(moves), info)

    c = target.model_log_norm
    lz_mean = _logmeanexp(log_z)
    if stalled:
        warnings.warn(
            f"in {stalled} of {len(moves)} SMC stages the particles were still "
            f"correlated with the stage's start after up to {max(stalled_moves)} "
            f"moves, with under {_STALL_ACCEPT:.0%} accepted: they stopped "
            f"exploring, and ln Z is likely biased low",
            RuntimeWarning, stacklevel=2)
    z = np.exp(log_z - log_z.max())
    se = float(z.std(ddof=1) / z.mean() / math.sqrt(G)) if G > 1 else math.nan
    if G > 1 and np.std(log_z, ddof=1) > _GROUP_SPREAD_WARN:
        warnings.warn(
            f"the {G} SMC groups disagree (ln Z spread {np.std(log_z, ddof=1):.2f} "
            f"nats): a group of {n_g} particles may be missing part of the "
            f"posterior, which biases ln Z low; use more particles",
            RuntimeWarning, stacklevel=2)

    U = U.reshape(-1, d).astype(np.float64)
    LL = LL.reshape(-1)
    tr = target.transform
    model = tr.model_np(U)

    precision = None
    if n_probe and target.has_hi:
        pick = rng.choice(U.shape[0], size=min(n_probe, U.shape[0]), replace=False)
        ll64 = np.array(target.log_likelihood_hi(mx.array(U[pick].astype(np.float32))),
                        dtype=np.float64)
        err = LL[pick] - ll64
        precision = {"n": int(pick.size), "mean": float(err.mean()),
                     "sd": float(err.std(ddof=1)) if pick.size > 1 else 0.0}

    return SMCResult(
        log_z=lz_mean + c, log_z_se=se, log_z_groups=log_z + c,
        names=list(tr.names), u=U, model=model,
        physical=tr.to_physical(model), log_likelihood=LL, betas=betas,
        moves=moves, accept=accepts, decorrelation=decorr, n_evals=n_evals,
        wall_time=time.perf_counter() - t0, precision=precision,
        stalled=stalled, unsettled=unsettled, ancestors=anc.reshape(-1),
        metadata=record("anvil.smc", _args, target))


# -- the cheap tier ------------------------------------------------------------

@dataclass
class EvidenceResult:
    """An evidence estimate from :func:`bridge_evidence` or
    :func:`laplace_evidence`: ``log_z``, its standard error ``log_z_se``
    (NaN where the method gives none), the ``method``, and method-specific
    ``details``."""

    log_z: float
    log_z_se: float
    method: str
    details: dict = field(default_factory=dict)
    wall_time: float = 0.0
    #: The record of how it was made (versions, machine, date, every
    #: argument of the call, the target; see :mod:`anvil.metadata`).
    metadata: dict = field(default_factory=dict)
    #: ``(draws, log_weights)`` from ``flow_evidence(..., keep_draws=True)``,
    #: for :func:`check_flow_evidence` to reuse; not saved.
    importance_draws: tuple | None = field(default=None, repr=False, compare=False)

    def save(self, path) -> None:
        """Write to ``path`` as JSON: the estimate, its details and
        ``metadata``. :meth:`load` reads it back."""
        from .metadata import dumps
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(dumps({"log_z": self.log_z, "log_z_se": self.log_z_se,
                            "method": self.method, "details": self.details,
                            "wall_time": self.wall_time, "metadata": self.metadata}))

    @classmethod
    def load(cls, path) -> "EvidenceResult":
        """Read a result written by :meth:`save`."""
        from .metadata import loads
        with open(path, encoding="utf-8") as fh:
            try:
                d = loads(fh.read())
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(f"{path} is not an EvidenceResult written by save") from exc
        return cls(log_z=float(d["log_z"]), log_z_se=float(d["log_z_se"]),
                   method=d["method"], details=d["details"],
                   wall_time=float(d["wall_time"]), metadata=d["metadata"])

    def __str__(self) -> str:
        se = "" if not np.isfinite(self.log_z_se) else f" +/- {self.log_z_se:.4f}"
        extra = ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                          for k, v in self.details.items())
        return f"anvil {self.method}: ln Z = {self.log_z:.4f}{se}  ({extra})"


def _draws_of(draws):
    """(draws, families): independent draws (n, d) or chains
    (n_draws, n_chains, d), and for an :class:`SMCResult` each particle's
    ancestor at the last resampling (else None). Accepts either array, a
    :class:`Results`, or an :class:`SMCResult`."""
    if isinstance(draws, SMCResult):
        return np.asarray(draws.u, dtype=np.float64), draws.ancestors
    if hasattr(draws, "get_chain"):
        from .flow import _good_chain
        draws = _good_chain(draws)[0]         # without the chains it flagged as lost
    a = np.asarray(draws, dtype=np.float64)
    if a.ndim not in (2, 3):
        raise ValueError(f"draws must be (n, dim) or (n_draws, n_chains, dim); got {a.shape}")
    return a, None


def _mvt(mu, L, nu):
    d = mu.size
    logdet = 2.0 * float(np.log(np.diag(L)).sum())
    c = (math.lgamma((nu + d) / 2) - math.lgamma(nu / 2)
         - 0.5 * d * math.log(nu * math.pi) - 0.5 * logdet)

    Linv_T = np.linalg.inv(L).T          # d x d, once: a matmul per call

    def logpdf(x):
        z = (x - mu) @ Linv_T
        return c - 0.5 * (nu + d) * np.log1p(np.einsum("ij,ij->i", z, z) / nu)

    def sample(n, rng):
        z = rng.standard_normal((n, d)) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
        return mu + z @ L.T

    return logpdf, sample


def _taus(F: np.ndarray, layout, families) -> np.ndarray:
    """How much each column of ``F`` (n, k) inflates the variance of its
    mean over that of n independent draws, at least 1: the integrated
    autocorrelation when the rows are chains (``layout`` is
    ``(n_draws, n_chains)``, rows in that order), the design effect of
    shared ancestry for SMC particles (``families``), else 1."""
    from .diagnostics import _ess_batched

    n, k = F.shape
    tau = np.ones(k)
    if layout is not None:
        ess = _ess_batched(F.reshape(*layout, k))
        ok = np.isfinite(ess)
        tau[ok] = np.maximum(1.0, n / np.maximum(ess[ok], 1.0))
    elif families is not None:
        # cluster-robust variance of the mean over families, against the
        # independent-draws one: the design effect of shared ancestry
        _, inv = np.unique(families, return_inverse=True)
        dev = F - F.mean(axis=0)
        for j in range(k):
            iid = float((dev[:, j] ** 2).sum())
            if iid > 0:
                clustered = float((np.bincount(inv, weights=dev[:, j]) ** 2).sum())
                tau[j] = max(1.0, clustered / iid)
    return tau


def _rel_var(lf: np.ndarray) -> float:
    """var(f) / mean(f)^2 from log f, in logs: with poor overlap most terms
    underflow, and the ratio reads 0/0 in linear space."""
    k = lf.size
    return max(math.exp(_logsumexp(2 * lf) - math.log(k)
                        - 2 * (_logsumexp(lf) - math.log(k))) - 1.0, 0.0)


def _meng_wong(l1: np.ndarray, l2: np.ndarray, layout=None, families=None):
    """Meng and Wong's optimal bridge between posterior draws (``l1``, log
    p/q there, in ``layout`` or ``families`` order) and independent
    proposal draws (``l2``, log p/q there). Returns ln r, its relative
    mean squared error, the proposal side's ESS and the posterior side's
    variance inflation."""
    n1, n2 = l1.size, l2.size
    s1, s2 = n1 / (n1 + n2), n2 / (n1 + n2)
    ls1, ls2 = math.log(s1), math.log(s2)
    lr = float(np.median(l1[np.isfinite(l1)]))
    for _ in range(10_000):
        num = _logsumexp(l2 - np.logaddexp(ls1 + l2, ls2 + lr)) - math.log(n2)
        den = _logsumexp(-np.logaddexp(ls1 + l1, ls2 + lr)) - math.log(n1)
        new = num - den
        done = abs(new - lr) < 1e-12
        lr = new
        if done:
            break

    # relative-MSE estimate (Fruhwirth-Schnatter 2004), with the posterior
    # side's variance inflated by its integrated autocorrelation
    lf1 = l2 - np.logaddexp(ls1 + l2, ls2 + lr)                 # at proposal draws
    lf2 = -np.logaddexp(ls1 + l1, ls2 + lr)                     # at posterior draws
    tau = float(_taus(np.exp(lf2 - lf2.max())[:, None], layout, families)[0])
    re2 = _rel_var(lf1) / n2 + tau * _rel_var(lf2) / n1
    w = np.exp(l2 - l2.max())
    return lr, re2, float(w.sum() ** 2 / (w * w).sum()), tau


def bridge_evidence(target: TransformedLogDensity, draws, *, nu: float = 5.0,
                    proposal=None, n_proposal: int | None = None, seed: int = 0,
                    max_rows: int = 1 << 15,
                    compile_step: bool = True) -> EvidenceResult:
    """ln Z by Meng and Wong's optimal bridge sampling.

    ``draws`` are posterior draws in u: an array ``(n, dim)`` of independent
    draws, an :class:`SMCResult`, or ``(n_draws, n_chains, dim)`` or a
    :class:`~anvil.Results`, whose autocorrelation the standard error then
    accounts for. SMC particles that share an ancestor are kept together
    (all in the fitted half or all in the bridged half) and counted as one
    cluster in the standard error. A Student-t proposal (``nu`` degrees of
    freedom) is fitted to a random half and the bridge uses the other half
    and ``n_proposal`` proposal draws (default: as many); then the halves
    swap, and ln Z is the mean of the two (``details["log_z_folds"]``).
    Batched evaluations of the target; the iteration runs on the host.

    ``proposal=flow`` (a trained :class:`~anvil.flow.Flow`) bridges between
    the flow and all the draws instead, in one fold. On a curved posterior
    the flow overlaps the draws far better than any Student-t, and the
    bridge uses both sides, so a flow that misses part of the posterior,
    which pulls :func:`flow_evidence` low, moves it much less (see
    :func:`check_flow_evidence`, which computes it with checks). The draws
    should not be the ones the flow was trained on: a flow fitted to the
    very points it is scored at sits slightly high there.

    The answer is only as good as the draws' mode weights: on a multimodal
    posterior, draws from MCMC chains that did not mix between modes give a
    wrong ln Z with a small error bar. ``details["proposal_ess"]`` (the
    effective sample size of the proposal-side ratios) falls when the
    proposal and posterior overlap poorly, and the standard error grows
    with it.

    ``compile_step=False`` evaluates the target uncompiled, for one that
    leaves MLX inside ``log_prob``.
    """
    _args = dict(locals())
    from .optimize import _Evaluator

    _require_proper(target)
    t0 = time.perf_counter()
    a, families = _draws_of(draws)
    rng = np.random.default_rng(seed)
    d = a.shape[-1]
    ev = _Evaluator(target.log_prob, compile_step=bool(compile_step),
                    max_rows=max_rows, name="the bridge-sampling target")
    c = target.log_norm_const

    if proposal is not None:
        _check_flow(target, proposal, "bridge_evidence", "proposal")
        layout = a.shape[:2] if a.ndim == 3 else None
        x = a.reshape(-1, d)
        l1 = ev.value(x) - _flow_log_q(proposal, x)
        n2 = int(n_proposal or x.shape[0])
        l2 = _flow_log_weights(target, proposal, n2, seed, max_rows, compile_step)
        lr, re2, prop_ess, tau = _meng_wong(l1, l2, layout, families)
        _warn_overlap(prop_ess, n2, "flow")
        return EvidenceResult(
            log_z=float(lr + c), log_z_se=float(math.sqrt(re2)), method="bridge",
            details={"proposal": "flow", "proposal_ess": prop_ess,
                     "n_posterior": int(x.shape[0]), "n_proposal": n2, "tau": float(tau)},
            wall_time=time.perf_counter() - t0,
            metadata=record("anvil.bridge_evidence", _args, target))

    if a.ndim == 3:
        # chains: fit on every other chain, bridge on the rest, so each
        # bridged chain keeps the time order its autocorrelation needs
        if a.shape[1] < 2:
            raise ValueError("bridge_evidence needs at least two chains")
        halves = [(a[:, 0::2], None), (a[:, 1::2], None)]
    elif families is not None:
        # whole families to one side, so the proposal is not fitted to the
        # ancestors it is then tested against
        ids = np.unique(families)
        side = np.isin(families, rng.permutation(ids)[: ids.size // 2])
        halves = [(a[side], families[side]), (a[~side], families[~side])]
    else:
        perm = rng.permutation(a.shape[0])
        k = a.shape[0] // 2
        halves = [(a[perm[:k]], None), (a[perm[k:]], None)]

    def fold(fit, use, fam_use):
        """One bridge: Student-t fitted to ``fit``, bridged with ``use``."""
        layout = use.shape[:2] if use.ndim == 3 else None
        fit = fit.reshape(-1, d)
        use = use.reshape(-1, d)
        cov = np.cov(fit.T).reshape(d, d)
        L = np.linalg.cholesky(cov + 1e-12 * np.trace(cov) / d * np.eye(d))
        logq, sample = _mvt(fit.mean(axis=0), L, float(nu))
        n2 = int(n_proposal or use.shape[0])
        prop = sample(n2, rng)
        l1 = ev.value(use) + c - logq(use)          # log p/q at posterior draws
        l2 = ev.value(prop) + c - logq(prop)        # log p/q at proposal draws
        lr, re2, prop_ess, tau = _meng_wong(l1, l2, layout, fam_use)
        return lr, re2, prop_ess, tau, use.shape[0], n2

    # both ways round, averaged: every draw is used on each side once,
    # which cut the error 15-25% on a Gaussian posterior (80 seeds, 500 to
    # 20,000 draws). The two halves share their draws, so the folds are not
    # independent: the error bar adds their spread to the independent one,
    # which measured rms z 0.8-1.0 where the independent one alone read 1.24
    (A, fa), (B, fb) = halves
    r1 = fold(A, B, fb)
    r2 = fold(B, A, fa)
    lr = 0.5 * (r1[0] + r2[0])
    re2 = 0.25 * (r1[1] + r2[1]) + (0.5 * (r1[0] - r2[0])) ** 2
    prop_ess, n2 = min(r1[2], r2[2]), r1[5]
    tau, n1 = max(r1[3], r2[3]), r1[4] + r2[4]
    _warn_overlap(prop_ess, n2, "Student-t")
    return EvidenceResult(
        log_z=float(lr), log_z_se=float(math.sqrt(re2)), method="bridge",
        details={"proposal": "student-t", "proposal_ess": prop_ess,
                 "n_posterior": int(n1), "n_proposal": n2, "nu": float(nu),
                 "tau": float(tau), "log_z_folds": (float(r1[0]), float(r2[0])),
                 "se_folds": (math.sqrt(r1[1]), math.sqrt(r2[1]))},
        wall_time=time.perf_counter() - t0,
        metadata=record("anvil.bridge_evidence", _args, target))


def _warn_overlap(prop_ess: float, n2: int, what: str) -> None:
    if prop_ess < _BRIDGE_MIN_ESS * n2:
        warnings.warn(
            f"bridge sampling: the {what} proposal overlaps the posterior "
            f"poorly (proposal ESS {prop_ess:.0f} of {n2}), so ln Z is "
            f"unreliable; anvil.smc does not depend on the proposal",
            RuntimeWarning, stacklevel=3)


def _check_flow(target, flow, fn: str, arg: str) -> None:
    from .flow import Flow
    if not isinstance(flow, Flow):
        raise TypeError(f"{fn}: {arg}= takes an anvil.flow.Flow, not "
                        f"{type(flow).__name__}; pass the flow you wrapped, not the FlowTarget")
    if int(flow.dim) != int(target.dim):
        raise ValueError(f"the flow has dim {flow.dim}, the target {target.dim}")


def _flow_log_q(flow, x: np.ndarray, temperature: float = 1.0,
                rows: int = 1 << 14) -> np.ndarray:
    """The flow's log-density at the rows of ``x`` (float64 numpy), with
    its base Gaussian's sd scaled by ``temperature``: the push-forward of a
    normalised density, so normalised at any temperature."""
    d = flow.dim
    const = -d * math.log(temperature) - 0.5 * d * math.log(2.0 * math.pi)
    out = []
    for i in range(0, x.shape[0], rows):
        z, ld = flow.inverse(mx.array(np.asarray(x[i:i + rows], dtype=np.float32)))
        lq = -0.5 * mx.sum(z * z, axis=1) / (temperature * temperature) + ld
        out.append(np.array(lq, dtype=np.float64) + const)
    return np.concatenate(out) if out else np.zeros(0)


def _gpd_fit(x: np.ndarray) -> float:
    """Shape of a generalized Pareto distribution fitted to the exceedances
    ``x`` (sorted ascending, positive): Zhang and Stephens' (2009) estimate
    with the weak prior toward 0.5 of Vehtari et al.'s PSIS."""
    n = x.size
    m = 30 + int(math.sqrt(n))
    b = 1.0 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b = b / (3.0 * x[int(n / 4 + 0.5) - 1]) + 1.0 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    ll = n * (np.log(-b / k) - k - 1.0)
    with np.errstate(over="ignore"):      # an overflowed sum is a weight of 0
        w = 1.0 / np.exp(ll - ll[:, None]).sum(axis=1)
    keep = w >= 10 * np.finfo(float).eps
    w, b = w[keep] / w[keep].sum(), b[keep]
    k = float(np.log1p(-np.sum(b * w) * x).mean())
    return (n * k + 10 * 0.5) / (n + 10)


def _pareto_khat(lw: np.ndarray) -> float:
    """Pareto smoothed importance sampling's k for log weights ``lw``: the
    tail shape of the largest weights. At k >= 0.7 the weights' variance is
    effectively infinite and the estimate unreliable (Vehtari et al.)."""
    lw = np.sort(lw[np.isfinite(lw)])
    n = lw.size
    m = int(math.ceil(min(0.2 * n, 3.0 * math.sqrt(n))))
    if m < 5 or n <= m:
        return math.nan
    top = lw[-1]
    x = np.exp(lw[-m:] - top) - math.exp(lw[-m - 1] - top)
    if not np.all(np.isfinite(x)) or x[-1] <= 0 or x[int(m / 4 + 0.5) - 1] <= 0:
        return math.nan
    return float(_gpd_fit(x))


def _flow_log_weights(target, flow, n, seed, max_rows, compile_step, keep_u=False):
    """log target - log flow at ``n`` flow draws, evaluated ``max_rows`` at
    a time; non-finite as -inf. With ``keep_u``, also the draws (float32).
    Shared by flow_evidence, bridge_evidence, check_flow_evidence and the
    flow report."""
    from .optimize import _Evaluator

    ev = _Evaluator(target.log_prob, compile_step=bool(compile_step),
                    max_rows=max_rows, name="the flow importance-sampling target")
    starts = list(range(0, n, max_rows))
    keys = mx.random.split(mx.random.key(seed), len(starts))

    def draws(i):
        m = min(max_rows, n - starts[i])
        u, logq = flow.sample(m, key=keys[i])
        mx.async_eval(u, logq)
        return m, u, logq

    # The next block's flow draws are queued while this block's target
    # values are read back: 1.6-3x faster on cheap targets, the same
    # weights bit for bit (the target sees the same padded float32 rows as
    # through _Evaluator.value). The synchronize lets a block's buffers go
    # before the next target block is allocated: without it the peak
    # doubled in about half the calls (167 against 84 MB at 10,000 points).
    lw, us, nxt = [], [], draws(0)
    for i in range(len(starts)):
        m, u, logq = nxt
        if keep_u:
            us.append(np.array(u, dtype=np.float32))
        size = min(1 << max(0, (m - 1).bit_length()), max_rows)   # as _Evaluator pads
        if size > m:
            u = mx.concatenate([u, mx.repeat(u[:1], size - m, axis=0)])
        v = ev._f(u)
        mx.async_eval(v)
        if i + 1 < len(starts):
            nxt = draws(i + 1)
        v = np.array(v, dtype=np.float64)[:m]
        mx.synchronize()
        lw.append(v - np.array(logq, dtype=np.float64))
    lw = np.concatenate(lw)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    return (lw, np.concatenate(us)) if keep_u else lw


def flow_evidence(target: TransformedLogDensity, flow, *, n: int = 262144, seed: int = 0,
                  max_rows: int = 1 << 10, compile_step: bool = True,
                  keep_draws: bool = False) -> EvidenceResult:
    """ln Z by importance sampling, with a trained :class:`~anvil.flow.Flow`
    as the proposal: ``n`` draws from the flow, weighted by target over
    flow. The standard error is the delta-method one, ``sqrt(1/ESS - 1/n)``.

    ``details["efficiency"]`` is the effective sample size as a fraction of
    ``n``. A warning fires below 0.01, where the error bar is no longer
    trustworthy. ``details["pareto_k"]`` is the tail shape of the weights
    (Pareto smoothed importance sampling's k; at 0.7 and above their
    variance is effectively infinite), reported but not warned on.

    **The error bar does not see posterior mass the flow misses.** Where
    the flow puts too little density, ln Z comes out low with an error bar
    that is too small, at an efficiency that need not look poor. On a
    banana, a flow reused for a likelihood three times wider gave
    efficiency 0.04 and ln Z 0.07-0.15 low, and k did not tell it from a
    good flow (0.57-0.65 against 0.67-0.72). On a 15-parameter planet+moon
    fit the flow put 1% of the evidence where the chains put 10-12%, and
    this returned ln Z 0.26-0.40 below the bridge estimates with an error
    bar of 0.10. Use the flow trained for this target, from
    :func:`anvil.flow.train` (training that starts from the prior), and
    check the estimate with :func:`check_flow_evidence`, which also needs
    posterior draws. ``keep_draws=True`` keeps the flow draws and their
    log weights in :attr:`EvidenceResult.importance_draws` (not saved), so
    the check can reuse them instead of drawing again.

    Measured on transit fits (10,000 points; references from an
    independent calculation): oblate, 3 seeds 84871.773-84871.788 (se
    0.007-0.012, efficiency 0.03-0.08) against 84871.8 +/- 0.1; spherical
    hybrid4, 84874.385-84874.388 against 84874.36. Default SMC was 0.1-0.45
    nats low on the oblate fit and Laplace 3-6 nats low on both. 262,144
    draws took 14 s at 66 ms per batched evaluation of 512.

    The target is evaluated ``max_rows`` draws at a time, and peak memory
    grows with ``max_rows`` times the data size: on a transit likelihood,
    about 8 bytes per row per data point (79 MB at 10,000 points, 392 MB at
    50,000, against 629 MB and 3.1 GB at 8,192 rows), for 10-15% more time.

    ``compile_step=False`` evaluates the target uncompiled, for one that
    leaves MLX inside ``log_prob``."""
    _args = dict(locals())
    _require_proper(target)
    from .flow import Flow
    if not isinstance(flow, Flow):
        raise TypeError(f"flow= takes an anvil.flow.Flow (the proposal), not "
                        f"{type(flow).__name__}; pass the flow you wrapped, not the FlowTarget")
    if int(flow.dim) != int(target.dim):
        raise ValueError(f"the flow has dim {flow.dim}, the target {target.dim}")
    if n < 100:
        raise ValueError(f"flow_evidence needs n >= 100 draws for an error bar, got {n}")
    t0 = time.perf_counter()
    out = _flow_log_weights(target, flow, n, seed, max_rows, compile_step, keep_u=keep_draws)
    lw = out[0] if keep_draws else out
    lz, ess = _forward_estimate(lw, "flow_evidence")
    if ess < 0.01 * n:
        warnings.warn(
            f"flow_evidence: importance efficiency {ess / n:.4f} (ESS {ess:.0f} of "
            f"{n}); the flow fits the posterior poorly and the error bar is not "
            f"trustworthy", RuntimeWarning, stacklevel=2)
    return EvidenceResult(
        log_z=float(lz + target.log_norm_const),
        log_z_se=float(math.sqrt(max(1.0 / ess - 1.0 / n, 0.0))),
        method="flow importance sampling",
        details={"efficiency": ess / n, "n": int(n), "pareto_k": _pareto_khat(lw)},
        wall_time=time.perf_counter() - t0,
        metadata=record("anvil.flow_evidence", _args, target),
        importance_draws=(out[1], lw) if keep_draws else None)


def _forward_estimate(lw: np.ndarray, caller: str) -> tuple[float, float]:
    """ln mean(w) and the ESS of importance log weights ``lw``."""
    lz = _logmeanexp(lw)
    if not np.isfinite(lz):
        raise ValueError(f"{caller}: the target is -inf at every flow draw")
    w = np.exp(lw - lw.max())
    return lz, float(w.sum() ** 2 / (w * w).sum())


# -- checking a flow's evidence ------------------------------------------------

#: check_flow_evidence's flags: the limits a planet+moon study tested on 16
#: cases with known ln Z, kept where anvil's own study (75 runs on three
#: toys, docs/evidence.md) agreed. Neither Pareto k is a flag: on good
#: flows the forward k reached 0.79 and the reverse k 0.99.
_CHECK_EFF = 0.01          # forward importance efficiency below this
_CHECK_FWD = 0.10          # |forward - bridge| above max(this, 3 bridge se)
_CHECK_REV = 0.15          # |reverse - bridge| above max(this, 3 bridge se)
_CHECK_NSE = 3.0
_CHECK_REGION = (4.0, 0.02)  # a supplied region: z and share difference
_CHECK_SCAN = (5.0, 0.03)    # a scanned region: z and share difference
_CHECK_RHAT = 1.05         # the draws' largest split R-hat
_CHECK_MAX_DRAWS = 32768
_CHECK_MIN_LEN = 8         # draws per chain kept by the thinning


@dataclass
class EvidenceCheck:
    """What :func:`check_flow_evidence` found.

    ``log_z`` and ``log_z_se`` are the value to quote: the bridge estimate,
    with its own standard error when nothing is flagged, and otherwise
    with the larger of that and the spread (largest minus smallest) of the
    finite forward, reverse and bridge estimates, which is an upper bound
    rather than a calibrated error bar. ``flags`` says why, one reason per entry; empty means none
    of the checks fired, not that the estimate is right (none of them sees
    posterior mass that neither the flow nor the draws reached).

    ``estimates`` holds each estimator's ``log_z``, ``log_z_se`` and its
    own diagnostics; ``coverage`` how much thinner the flow is than the
    posterior at the draws; ``regions`` and ``scan`` each region's share
    of the evidence by forward importance sampling (``flow``) against its
    share of the draws (``draws``), with ``z`` their difference over its
    standard error; ``draws`` what the draws were."""

    log_z: float
    log_z_se: float
    flags: list[str]
    estimates: dict
    coverage: dict
    regions: list[dict]
    scan: list[dict]
    draws: dict
    wall_time: float = 0.0
    #: The record of how it was made (see :mod:`anvil.metadata`).
    metadata: dict = field(default_factory=dict)

    @property
    def flagged(self) -> bool:
        return bool(self.flags)

    _FIELDS = ("log_z", "log_z_se", "flags", "estimates", "coverage", "regions",
               "scan", "draws", "wall_time", "metadata")

    def save(self, path) -> None:
        """Write to ``path`` as JSON; :meth:`load` reads it back."""
        from .metadata import dumps
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(dumps({k: getattr(self, k) for k in self._FIELDS}))

    @classmethod
    def load(cls, path) -> "EvidenceCheck":
        """Read a check written by :meth:`save`."""
        from .metadata import loads
        with open(path, encoding="utf-8") as fh:
            try:
                d = loads(fh.read())
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(f"{path} is not an EvidenceCheck written by save") from exc
        return cls(**{k: d[k] for k in cls._FIELDS})

    def __str__(self) -> str:
        e = self.estimates
        how = ("bridge; error: spread of the three estimates" if self.flags
               else "bridge, nothing flagged")
        lines = [f"anvil check_flow_evidence: ln Z = {self.log_z:.4f} "
                 f"+/- {self.log_z_se:.4f}  ({how})"]
        f, r, b = e["forward"], e["reverse"], e["bridge"]
        lines.append(f"  forward {f['log_z']:.4f} +/- {f['log_z_se']:.4f}  efficiency "
                     f"{f['efficiency']:.4g}, k {f['pareto_k']:.2f}"
                     + ("  (not quotable: flagged)" if self.flags else ""))
        lines.append(f"  reverse {r['log_z']:.4f} +/- {r['log_z_se']:.4f}  k "
                     f"{r['pareto_k']:.2f}, temperature {r['temperature']:g}")
        lines.append(f"  bridge  {b['log_z']:.4f} +/- {b['log_z_se']:.4f}  proposal ESS "
                     f"{b['proposal_ess']:.0f}")
        c = self.coverage
        lines.append(f"  coverage: KL(p||q) {c['kl']:.3f}; flow >10x too thin at "
                     f"{100 * c['thin_10']:.1f}% of draws, >100x at {100 * c['thin_100']:.1f}%")
        dr = self.draws
        rh = dr.get("rhat_max")
        lines.append(f"  draws: {dr['n']} ({dr['kind']})"
                     + (f", largest split R-hat {rh:.3f}" if rh is not None else ""))
        for row in self.regions:
            lines.append(f"  region {row['region']}: flow {row['flow']:.4f}, draws "
                         f"{row['draws']:.4f} (z {row['z']:.1f})"
                         + ("  FLAGGED" if row["flagged"] else ""))
        worst = sorted(self.scan, key=lambda r: -r["z"])[:4]
        if worst:
            lines.append("  scan, largest differences: " + "; ".join(
                f"{r['region']} {r['flow']:.3f}/{r['draws']:.3f} (z {r['z']:.1f})"
                for r in worst))
        if self.flags:
            lines.append(f"  flags ({len(self.flags)}):")
            lines.extend(f"    - {m}" for m in self.flags)
        return "\n".join(lines)


def _check_draws(draws, max_draws, rng):
    """The draws as (array (n, d) or (n_draws, n_chains, d), families,
    facts): lost chains dropped from a Results, thinned to at most
    ``max_draws`` (chains keep their time order)."""
    from .diagnostics import split_rhat
    from .flow import _good_chain

    facts = {}
    if hasattr(draws, "get_chain"):
        a, lost = _good_chain(draws)
        a = np.asarray(a, dtype=np.float64)
        facts["kind"] = "chains"
        facts["lost_chains"] = int(lost.size)
        families = None
    else:
        a, families = _draws_of(draws)
        facts["kind"] = ("smc particles" if isinstance(draws, SMCResult)
                         else "chains" if a.ndim == 3 else "independent draws")
        if isinstance(draws, SMCResult):
            facts["smc_stalled"] = int(draws.stalled)
    total = int(np.prod(a.shape[:-1]))
    if max_draws is not None and total > max_draws:
        if a.ndim == 3:
            # thin in time, but keep at least _CHECK_MIN_LEN draws per chain
            # (R-hat and the autocorrelation need them), then drop whole
            # chains if that is still too many
            n_d, n_c = a.shape[:2]
            keep = min(n_d, max(_CHECK_MIN_LEN, max_draws // n_c))
            a = a[::-1][::math.ceil(n_d / keep)][::-1]   # keeps each chain's last draw
            if a.shape[0] * n_c > max_draws:
                a = a[:, np.sort(rng.choice(n_c, max(2, max_draws // a.shape[0]),
                                            replace=False))]
        else:
            idx = np.sort(rng.choice(a.shape[0], max_draws, replace=False))
            a = a[idx]
            families = families[idx] if families is not None else None
    if a.ndim == 3:
        rh = (split_rhat(a) if a.shape[1] >= 2 and a.shape[0] >= 4
              else np.full(a.shape[-1], np.nan))
        # None where no coordinate's R-hat could be computed (too few
        # draws, or chains that never moved): flagged, not read as converged
        facts["rhat_max"] = float(np.max(rh)) if np.all(np.isfinite(rh)) else None
    facts["n"] = int(np.prod(a.shape[:-1]))
    facts["thinned_from"] = total
    return a, families, facts


def _share_rows(names, in_f, in_p, w, layout, families, limits):
    """Each region's share of the evidence by forward importance sampling
    (indicators ``in_f`` (n_f, k) at the flow draws, weights ``w``)
    against its share of the posterior draws (``in_p`` (n_p, k))."""
    if not names:
        return []
    W = w.sum()
    s_f = (w[:, None] * in_f).sum(axis=0) / W
    se_f = np.sqrt(((w[:, None] * (in_f - s_f)) ** 2).sum(axis=0)) / W
    P = in_p.astype(np.float64)
    s_p = P.mean(axis=0)
    tau = _taus(P, layout, families)
    se_p = np.sqrt(tau * s_p * (1 - s_p) / P.shape[0])
    z_lim, d_lim = limits
    rows = []
    for j, name in enumerate(names):
        diff = abs(float(s_f[j] - s_p[j]))
        se = math.hypot(float(se_f[j]), float(se_p[j]))
        z = diff / se if se > 0 else (math.inf if diff > 0 else 0.0)
        rows.append({"region": name, "flow": float(s_f[j]), "draws": float(s_p[j]),
                     "z": float(z), "flagged": bool(z > z_lim and diff > d_lim)})
    return rows


def check_flow_evidence(target: TransformedLogDensity, flow, draws, *, forward=None,
                        n: int = 262144, temperature: float = 0.8, regions=None,
                        scan: float | None = 0.2, max_draws: int | None = _CHECK_MAX_DRAWS,
                        seed: int = 0, max_rows: int = 1 << 10,
                        compile_step: bool = True) -> EvidenceCheck:
    """Check :func:`flow_evidence` against posterior draws, and say which
    ln Z to quote.

    ``draws`` are posterior draws in u, as for :func:`bridge_evidence` (a
    :class:`~anvil.Results`, whose lost chains are left out, an
    :class:`SMCResult`, or an array), ideally not the ones the flow was
    trained on: the chains of a run after training. They are thinned to at
    most ``max_draws`` and the target is evaluated once at each.
    ``forward`` is a :func:`flow_evidence` result made with
    ``keep_draws=True`` for this target and flow, to reuse its draws;
    otherwise ``n`` flow draws are made (the same cost as
    :func:`flow_evidence`). Nothing else is sampled.

    Three estimates of ln Z:

    * **forward**: importance sampling from the flow, as
      :func:`flow_evidence`. Low when the flow misses posterior mass.
    * **reverse**: 1/Z from the draws, with the flow at ``temperature``
      (its base Gaussian narrowed, which keeps the ratio bounded) as the
      normalised reference (Gelfand and Dey; the "learned harmonic mean").
      High when the flow is too broad.
    * **bridge**: Meng and Wong's optimal bridge between the flow draws and
      the draws, which uses both sides.

    The checks, each a flag when it fires: forward efficiency below 0.01;
    forward and bridge more than max(0.1, 3 bridge se) apart, and reverse and bridge more than
    max(0.15, 3 bridge se); the draws' largest split R-hat above 1.05 (or
    stalled SMC stages); and each region's share of the evidence (forward
    importance sampling) against its share of the draws. Regions come from
    ``regions``, a function of the model values (an ``(n, dim)`` array,
    the values the likelihood sees) returning a label per row, flagged at
    4 sigma and 0.02 apart; and from a scan of the lowest and highest
    ``scan`` fraction of every coordinate (``scan=None`` skips it), flagged
    at 5 sigma and 0.03, which names a direction the flow under-weights
    without being told where to look. Both Pareto k (forward and reverse)
    and the coverage (KL(p||q), and the share of draws where the flow is
    10x and 100x too thin) are reported, not flagged: none of them
    separated good flows from bad ones.

    Measured on three toys with closed-form ln Z (a banana, a 6-d banana,
    a two-mode 4-d mixture; 5 seeds each; docs/evidence.md has the
    tables): 45 good flows (fitted to 40,000 or 4,000 posterior draws,
    checked against exact draws or ensemble chains) raised no flags, and
    the bridge's own error bar held (rms error / se 0.9, largest 2.2); 30
    broken flows (fitted without the top 20% of one coordinate, or to
    draws shrunk 40% toward their mean) were all flagged, with the bridge
    within 0.10 nats of the truth where the forward estimate was up to 3.3
    nats off, and the quoted error covering the truth in every case.

    None of this sees posterior mass that neither the flow nor the draws
    reached. ``compile_step=False`` evaluates the target uncompiled."""
    _args = dict(locals())
    from .optimize import _Evaluator

    _require_proper(target)
    _check_flow(target, flow, "check_flow_evidence", "flow")
    if not temperature > 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if scan is not None and not 0 < scan < 0.5:
        raise ValueError(f"scan is the fraction at each end, in (0, 0.5); got {scan}")
    if forward is None and n < 100:
        raise ValueError(f"check_flow_evidence needs n >= 100 flow draws, got {n}")
    if max_draws is not None and max_draws < 100:
        raise ValueError(f"max_draws must be at least 100, got {max_draws}")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    c = target.log_norm_const
    d = int(target.dim)

    a, families, facts = _check_draws(draws, max_draws, rng)
    if a.shape[-1] != d:
        raise ValueError(f"draws have {a.shape[-1]} columns, the target {d}")
    layout = a.shape[:2] if a.ndim == 3 else None
    x = a.reshape(-1, d)
    ev = _Evaluator(target.log_prob, compile_step=bool(compile_step),
                    max_rows=max_rows, name="the evidence-check target")
    lp = ev.value(x)
    if not np.all(np.isfinite(lp)):
        raise ValueError(f"the target is not finite at {int((~np.isfinite(lp)).sum())} of "
                         f"the {lp.size} posterior draws")

    # forward: importance sampling from the flow
    if forward is not None:
        kept = getattr(forward, "importance_draws", None)
        if kept is None:
            raise ValueError("forward= needs a flow_evidence result made with keep_draws=True")
        u_f, lw = kept
        if u_f.shape[-1] != d:
            raise ValueError(f"forward's draws have {u_f.shape[-1]} columns, the target {d}")
        meta = forward.metadata or {}
        made_with = (meta.get("arguments", {}).get("flow") or {}).get("fingerprint")
        if made_with != flow.fingerprint:
            raise ValueError("forward= was made with another flow (or this flow before it "
                             "was refitted): its draws do not fit this flow's density")
        if meta.get("target") != describe_target(target):
            raise ValueError("forward= was made for another target")
    else:
        lw, u_f = _flow_log_weights(target, flow, n, seed, max_rows, compile_step, keep_u=True)
    lzf, ess = _forward_estimate(lw, "check_flow_evidence")
    n_f = lw.size
    est_f = {"log_z": float(lzf + c), "log_z_se": float(math.sqrt(max(1 / ess - 1 / n_f, 0))),
             "efficiency": ess / n_f, "pareto_k": _pareto_khat(lw), "n": int(n_f)}

    # bridge: the flow draws against the posterior draws
    lq = _flow_log_q(flow, x)
    lr, re2, prop_ess, tau = _meng_wong(lp - lq, lw, layout, families)
    est_b = {"log_z": float(lr + c), "log_z_se": float(math.sqrt(re2)),
             "proposal_ess": prop_ess, "tau": float(tau)}

    # reverse: 1/Z = E_p[q_T / p~]
    r = _flow_log_q(flow, x, temperature) - lp
    tau_r = float(_taus(np.exp(r - r.max())[:, None], layout, families)[0])
    est_r = {"log_z": float(-_logmeanexp(r) + c),
             "log_z_se": float(math.sqrt(tau_r * _rel_var(r) / r.size)),
             "pareto_k": _pareto_khat(r), "temperature": float(temperature),
             "tau": tau_r}

    # coverage: log posterior / flow at the draws, posterior normalised by bridge
    lpq = lp + c - est_b["log_z"] - lq
    coverage = {"kl": float(lpq.mean()), "thin_10": float((lpq > math.log(10)).mean()),
                "thin_100": float((lpq > math.log(100)).mean())}

    # regions: forward importance sampling's shares against the draws'
    w = np.exp(lw - lw.max())
    region_rows = []
    if regions is not None:
        tr = target.transform
        lab_p = np.asarray(regions(tr.model_np(x)))
        lab_f = np.asarray(regions(tr.model_np(np.asarray(u_f, dtype=np.float64))))
        if lab_p.shape != (x.shape[0],) or lab_f.shape != (u_f.shape[0],):
            raise ValueError("regions must return one label per row")
        labels = sorted(set(np.unique(lab_p).tolist()) | set(np.unique(lab_f).tolist()),
                        key=str)
        region_rows = _share_rows([str(v) for v in labels],
                                  np.stack([lab_f == v for v in labels], axis=1),
                                  np.stack([lab_p == v for v in labels], axis=1),
                                  w, layout, families, _CHECK_REGION)
    scan_rows = []
    if scan is not None:
        names = list(getattr(target, "names", None) or [f"u{j}" for j in range(d)])
        lo, hi = np.quantile(x, scan, axis=0), np.quantile(x, 1 - scan, axis=0)
        q = round(100 * scan)
        scan_rows = _share_rows(
            [s for nm in names for s in (f"{nm} lowest {q}%", f"{nm} highest {q}%")],
            np.stack([m for j in range(d) for m in (u_f[:, j] <= lo[j], u_f[:, j] >= hi[j])],
                     axis=1),
            np.stack([m for j in range(d) for m in (x[:, j] <= lo[j], x[:, j] >= hi[j])],
                     axis=1),
            w, layout, families, _CHECK_SCAN)

    flags = []
    bad = [k for k, v in (("forward", est_f), ("reverse", est_r), ("bridge", est_b))
           if not (np.isfinite(v["log_z"]) and np.isfinite(v["log_z_se"]))]
    if bad:
        flags.append(f"not finite: the {', '.join(bad)} estimate"
                     + ("s" if len(bad) > 1 else "") + " (overflow in the flow or the target?)")
    if est_f["efficiency"] < _CHECK_EFF:
        flags.append(f"forward importance efficiency {est_f['efficiency']:.4f}, below "
                     f"{_CHECK_EFF}: the flow fits the posterior poorly")
    seb = est_b["log_z_se"]
    for key, est, lim in (("forward", est_f, _CHECK_FWD), ("reverse", est_r, _CHECK_REV)):
        gap = est["log_z"] - est_b["log_z"]
        if abs(gap) > max(lim, _CHECK_NSE * seb):
            flags.append(f"{key} and bridge differ by {gap:+.3f} nats (limit "
                         f"{max(lim, _CHECK_NSE * seb):.3f})")
    if "rhat_max" in facts:
        if facts["rhat_max"] is None:
            flags.append("split R-hat could not be computed for the draws (fewer than 4 "
                         "per chain, fewer than 2 chains, or chains that never moved): "
                         "their convergence is unchecked, and bridge and reverse rely on them")
        elif facts["rhat_max"] > _CHECK_RHAT:
            flags.append(f"the draws have split R-hat up to {facts['rhat_max']:.3f}: they may "
                         f"not represent the posterior, and bridge and reverse rely on them")
    if facts.get("smc_stalled"):
        flags.append(f"the SMC run stalled in {facts['smc_stalled']} stages: its particles "
                     f"may under-cover the posterior")
    for kind, rows in (("region", region_rows), ("scan", scan_rows)):
        for row in rows:
            if row["flagged"]:
                flags.append(f"{kind} {row['region']}: {row['flow']:.4f} of the evidence by "
                             f"forward importance sampling against {row['draws']:.4f} of "
                             f"the draws (z {row['z']:.1f})")

    log_z, log_z_se = est_b["log_z"], seb
    if flags:
        vals = [v["log_z"] for v in (est_f, est_r, est_b) if np.isfinite(v["log_z"])]
        if vals:
            log_z_se = max(seb, max(vals) - min(vals))
    return EvidenceCheck(
        log_z=float(log_z), log_z_se=float(log_z_se), flags=flags,
        estimates={"forward": est_f, "reverse": est_r, "bridge": est_b},
        coverage=coverage, regions=region_rows, scan=scan_rows, draws=facts,
        wall_time=time.perf_counter() - t0,
        metadata=record("anvil.check_flow_evidence", _args, target))


def laplace_evidence(target: TransformedLogDensity, opt=None, **optimize_kwargs) -> EvidenceResult:
    """ln Z from a Gaussian at the mode of the posterior in u.

    ``opt`` is an :class:`~anvil.OptimizeResult` from
    ``optimize(target, objective="density")``; if omitted, that call is
    made with ``optimize_kwargs``. A floor, not an answer: measured 2.4 nats
    low on a spherical transit fit, and undefined where the mode is on a
    bound or the curvature is not negative definite (it raises there).
    """
    _args = dict(locals())
    from .optimize import optimize

    _require_proper(target)
    t0 = time.perf_counter()
    if opt is None:
        opt = optimize(target, objective="density", **optimize_kwargs)
    if opt.objective != "density":
        raise ValueError("laplace_evidence needs optimize(..., objective='density'): "
                         "the mode of the posterior in u, Jacobian included")
    if opt.cov_u is None or opt.at_bound.any():
        raise ValueError("no Laplace approximation: the mode is on a bound or its "
                         "curvature is not negative definite")
    sign, logdet = np.linalg.slogdet(opt.cov_u)
    lz = opt.log_value + 0.5 * target.dim * math.log(2 * math.pi) + 0.5 * logdet
    return EvidenceResult(log_z=float(lz), log_z_se=math.nan, method="laplace",
                          details={"converged": bool(opt.converged),
                                   "log_density_at_mode": float(opt.log_value)},
                          wall_time=time.perf_counter() - t0,
                          metadata=record("anvil.laplace_evidence", _args, target))
