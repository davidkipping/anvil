"""check_flow_evidence, the flow proposal for bridge_evidence, and the
Pareto k on flow_evidence, against a banana with a closed-form ln Z.

Three flows: one fitted to exact posterior draws, one fitted without the
top 20% of y (it misses part of the posterior), and one fitted to draws
shrunk 40% toward their mean (too narrow). The draws checked against are
independent of the ones the flows were fitted to.
"""

import math

import numpy as np
import pytest

import anvil
from anvil import ParamSpec, Transform, TransformedLogDensity
from anvil.evidence import EvidenceCheck, _pareto_khat
from anvil.flow import Flow
from anvil.priors import Gaussian

SY = 0.1


def _banana():
    specs = [ParamSpec("x", prior=Gaussian(1.0, 1.0)),
             ParamSpec("y", prior=Gaussian(0.0, 10.0))]

    def ll(v):
        return -0.5 * ((v[:, 1] - v[:, 0] ** 2) / SY) ** 2

    const = -math.log(SY) - 0.5 * math.log(2 * math.pi)
    return TransformedLogDensity(ll, Transform(specs), model_log_norm=const)


def _banana_log_z():
    x = np.linspace(-9.0, 11.0, 400_001)
    s2 = 100.0 + SY ** 2
    f = (np.exp(-0.5 * (x - 1) ** 2) / math.sqrt(2 * math.pi)
         * np.exp(-0.5 * x ** 4 / s2) / math.sqrt(2 * math.pi * s2))
    return math.log(np.trapezoid(f, x))


def _banana_draws(n, seed):
    rng = np.random.default_rng(seed)
    x = 1.0 + rng.standard_normal(8 * n)
    w = np.exp(-0.5 * x ** 4 / (100.0 + SY ** 2))
    x = x[rng.choice(len(x), n, p=w / w.sum())]
    var = 1.0 / (1.0 / 100.0 + 1.0 / SY ** 2)
    y = var * x ** 2 / SY ** 2 + math.sqrt(var) * rng.standard_normal(n)
    return np.stack([x, y], axis=1)


def _fit(x, seed=0):
    f = Flow(2, seed=seed)
    f.fit(x.astype(np.float32), max_steps=3000, seed=seed)
    return f


@pytest.fixture(scope="module")
def flows():
    train = _banana_draws(40_000, seed=1)
    mu = train.mean(axis=0)
    return {"good": _fit(train),
            "missing": _fit(train[train[:, 1] < np.quantile(train[:, 1], 0.8)]),
            "narrow": _fit(mu + 0.6 * (train - mu))}


@pytest.fixture(scope="module")
def post():
    return _banana_draws(20_000, seed=2)


# -- Pareto k ------------------------------------------------------------------

def test_pareto_k_recovers_known_tail_shapes():
    rng = np.random.default_rng(0)
    for xi in (0.2, 0.5, 1.0):
        ks = [_pareto_khat(-xi * np.log1p(-rng.random(100_000))) for _ in range(8)]
        assert abs(np.mean(ks) - xi) < 0.1, (xi, ks)
    assert _pareto_khat(rng.standard_normal(100_000)) < 0.4      # light tail
    assert math.isnan(_pareto_khat(np.zeros(10)))                 # too few


def test_flow_evidence_reports_k_and_keeps_its_draws_unsaved(flows, tmp_path):
    t = _banana()
    ev = anvil.flow_evidence(t, flows["good"], n=4096, keep_draws=True)
    u, lw = ev.importance_draws
    assert u.shape == (4096, 2) and lw.shape == (4096,)
    assert np.isfinite(ev.details["pareto_k"])
    assert anvil.flow_evidence(t, flows["good"], n=4096).importance_draws is None
    ev.save(tmp_path / "ev.json")
    back = anvil.EvidenceResult.load(tmp_path / "ev.json")
    assert back.importance_draws is None and back.log_z == ev.log_z


# -- bridge_evidence with a flow proposal -----------------------------------------

def test_bridge_with_a_flow_proposal(flows, post):
    t, lz = _banana(), _banana_log_z()
    br = anvil.bridge_evidence(t, post, proposal=flows["good"])
    assert br.details["proposal"] == "flow"
    assert abs(br.log_z - lz) < max(4 * br.log_z_se, 0.005)
    # one chain is enough: nothing is fitted to the draws
    one = anvil.bridge_evidence(t, post[:, None, :][:4000], proposal=flows["good"])
    assert abs(one.log_z - lz) < max(4 * one.log_z_se, 0.01)
    # the default is still the Student-t
    assert anvil.bridge_evidence(t, post[:4000]).details["proposal"] == "student-t"


def _forward_failed(est, lz):
    """A flow that misses mass fails forward importance sampling one of two
    ways: no flow draw lands where it misses (most seeds), and ln Z comes
    out low with a small error bar at an efficiency that can look healthy;
    or a few do, with huge weights, and the efficiency collapses."""
    return est["log_z"] - lz < -0.1 or est["efficiency"] < 0.01


def test_bridge_with_a_flow_that_misses_mass_stays_close(flows, post):
    t, lz = _banana(), _banana_log_z()
    fwd = anvil.flow_evidence(t, flows["missing"], n=65536, seed=1)
    assert _forward_failed({"log_z": fwd.log_z, **fwd.details}, lz)
    br = anvil.bridge_evidence(t, post, proposal=flows["missing"])
    assert abs(br.log_z - lz) < 0.03


def test_bridge_refuses_a_wrapped_flow(flows, post):
    t = _banana()
    with pytest.raises(TypeError, match="anvil.flow.Flow"):
        anvil.bridge_evidence(t, post, proposal=flows["good"].wrap(t))


# -- check_flow_evidence ------------------------------------------------------

def test_check_raises_no_flags_on_a_good_flow(flows, post):
    t, lz = _banana(), _banana_log_z()
    chk = anvil.check_flow_evidence(t, flows["good"], post, n=65536)
    assert chk.flags == [], chk.flags
    assert not chk.flagged
    e = chk.estimates
    assert chk.log_z == e["bridge"]["log_z"] and chk.log_z_se == e["bridge"]["log_z_se"]
    for k in ("forward", "reverse", "bridge"):
        assert abs(e[k]["log_z"] - lz) < max(4 * e[k]["log_z_se"], 0.01), (k, e[k])
    assert chk.draws["kind"] == "independent draws" and chk.draws["n"] == 20_000
    assert len(chk.scan) == 4 and chk.regions == []


def test_check_flags_a_flow_that_misses_part_of_the_posterior(flows, post):
    t, lz = _banana(), _banana_log_z()
    for seed in (0, 1):
        chk = anvil.check_flow_evidence(t, flows["missing"], post, n=65536, seed=seed)
        assert chk.flagged
        e = chk.estimates
        assert _forward_failed(e["forward"], lz)
        assert abs(chk.log_z - lz) < 0.03                     # the bridge value
        assert chk.log_z_se >= abs(e["forward"]["log_z"] - e["bridge"]["log_z"])
        if e["forward"]["efficiency"] >= 0.01:
            # confidently low: the scan names the part of the posterior missed
            assert any("forward and bridge" in m for m in chk.flags)
            assert any(r["flagged"] for r in chk.scan if r["region"] == "y highest 20%")
        else:
            assert any("efficiency" in m for m in chk.flags)
        assert "not quotable" in str(chk)


def test_check_flags_a_narrow_flow(flows, post):
    t, lz = _banana(), _banana_log_z()
    chk = anvil.check_flow_evidence(t, flows["narrow"], post, n=65536)
    assert chk.flagged
    assert any("forward and bridge" in m for m in chk.flags)
    assert abs(chk.log_z - lz) < abs(chk.estimates["forward"]["log_z"] - lz)


def test_check_on_mcmc_chains_in_flow_coordinates(flows):
    t, lz = _banana(), _banana_log_z()
    f = flows["good"]
    z0 = f.to_latent(np.asarray(f.sample(256, seed=5)[0]))
    res = anvil.run(anvil.EnsembleKernel(f.wrap(t), seed=5), f.wrap(t), z0,
                    n_warmup=300, n_samples=400, thin=5, seed=5)
    chk = anvil.check_flow_evidence(t, f, res, n=65536)
    assert chk.draws["kind"] == "chains" and chk.draws["rhat_max"] < 1.05
    assert chk.flags == [], chk.flags
    assert abs(chk.log_z - lz) < max(4 * chk.log_z_se, 0.01)


def test_check_user_regions_in_model_values(flows, post):
    t = _banana()

    def where(v):                       # model values, as the likelihood sees them
        return np.where(v[:, 1] > 3.0, "y > 3", "y <= 3")

    good = anvil.check_flow_evidence(t, flows["good"], post, n=65536, regions=where, scan=None)
    assert [r["region"] for r in good.regions] == ["y <= 3", "y > 3"]
    assert not any(r["flagged"] for r in good.regions) and good.scan == []
    assert abs(sum(r["draws"] for r in good.regions) - 1) < 1e-12
    hits = 0
    for seed in (1, 2, 3):
        bad = anvil.check_flow_evidence(t, flows["missing"], post, n=65536, seed=seed,
                                        regions=where, scan=None)
        hit = [r for r in bad.regions if r["region"] == "y > 3"][0]
        if bad.estimates["forward"]["efficiency"] >= 0.01:
            assert hit["flagged"] and hit["flow"] < hit["draws"]
            assert any(m.startswith("region y > 3") for m in bad.flags)
            hits += 1
    assert hits >= 1          # measured: seeds 1-3 all confidently low on Apple GPU


def test_check_reuses_a_kept_forward_estimate(flows, post):
    t = _banana()
    ev = anvil.flow_evidence(t, flows["good"], n=16384, seed=3, keep_draws=True)
    a = anvil.check_flow_evidence(t, flows["good"], post, forward=ev)
    b = anvil.check_flow_evidence(t, flows["good"], post, n=16384, seed=3)
    assert a.estimates["forward"]["log_z"] == pytest.approx(ev.log_z, abs=1e-12)
    assert a.estimates == b.estimates
    with pytest.raises(ValueError, match="keep_draws=True"):
        anvil.check_flow_evidence(t, flows["good"], post,
                                  forward=anvil.flow_evidence(t, flows["good"], n=1024))


def test_check_flags_chains_that_disagree(flows, post):
    # four "chains" each stuck in its own quarter of the banana
    t = _banana()
    order = np.argsort(post[:, 0])
    chains = np.stack(np.split(post[order][:20_000], 4), axis=1)      # (5000, 4, 2)
    chk = anvil.check_flow_evidence(t, flows["good"], chains, n=16384)
    assert chk.draws["rhat_max"] > 1.05
    assert any("R-hat" in m for m in chk.flags)


def test_check_thins_long_chains_keeping_their_layout(flows, post):
    t = _banana()
    chains = post.reshape(2000, 10, 2)
    chk = anvil.check_flow_evidence(t, flows["good"], chains, n=16384, max_draws=5000)
    assert chk.draws["thinned_from"] == 20_000
    assert chk.draws["n"] == 500 * 10 and chk.draws["kind"] == "chains"


def test_check_save_load_and_print(flows, post, tmp_path):
    t = _banana()
    chk = anvil.check_flow_evidence(t, flows["missing"], post, n=16384)
    chk.save(tmp_path / "c.json")
    back = EvidenceCheck.load(tmp_path / "c.json")
    assert back.flags == chk.flags and back.log_z == chk.log_z
    assert back.estimates == chk.estimates and back.scan == chk.scan
    assert back.metadata["kind"] == "anvil.check_flow_evidence"
    s = str(back)
    assert s.startswith("anvil check_flow_evidence: ln Z") and "flags (" in s


def test_check_arguments_are_checked(flows, post):
    t = _banana()
    with pytest.raises(TypeError, match="anvil.flow.Flow"):
        anvil.check_flow_evidence(t, flows["good"].wrap(t), post)
    with pytest.raises(ValueError, match="scan"):
        anvil.check_flow_evidence(t, flows["good"], post, scan=0.6)
    with pytest.raises(ValueError, match="temperature"):
        anvil.check_flow_evidence(t, flows["good"], post, temperature=0.0)
    with pytest.raises(ValueError, match="columns"):
        anvil.check_flow_evidence(t, flows["good"], post[:, :1])
    with pytest.raises(ValueError, match="one label per row"):
        anvil.check_flow_evidence(t, flows["good"], post, n=1024,
                                  regions=lambda v: np.zeros(3))


def test_check_refuses_a_forward_estimate_from_another_flow(flows, post):
    t = _banana()
    ev = anvil.flow_evidence(t, flows["missing"], n=1024, keep_draws=True)
    with pytest.raises(ValueError, match="another flow"):
        anvil.check_flow_evidence(t, flows["good"], post, forward=ev)
    with pytest.raises(ValueError, match="n >= 100"):
        anvil.check_flow_evidence(t, flows["good"], post, n=0)


def test_check_flags_chains_too_short_for_r_hat(flows, post):
    t = _banana()
    chk = anvil.check_flow_evidence(t, flows["good"], post.reshape(2, 10_000, 2), n=16384)
    assert chk.draws["rhat_max"] is None
    assert any("could not be computed" in m for m in chk.flags)


def test_thinning_a_wide_ensemble_keeps_enough_draws_per_chain(flows, post):
    t = _banana()
    chk = anvil.check_flow_evidence(t, flows["good"], post.reshape(20, 1000, 2),
                                    n=16384, max_draws=5000)
    assert chk.draws["n"] <= 5000 and chk.draws["rhat_max"] is not None
    assert not any("R-hat" in m for m in chk.flags)


class _Run:
    """A stand-in Results: chains, with some flagged as lost."""

    def __init__(self, chain, lost):
        self._chain, self.extras = chain, {"lost_chains": lost}

    def get_chain(self):
        return self._chain


def test_bridge_leaves_out_lost_chains(flows, post):
    t = _banana()
    chains = post.reshape(2000, 10, 2).copy()
    chains[:, 3] = [5.0, -40.0]                       # a walker lost far outside
    with_lost = anvil.bridge_evidence(t, _Run(chains, [3]), proposal=flows["good"])
    clean = anvil.bridge_evidence(t, np.delete(chains, 3, axis=1), proposal=flows["good"])
    assert with_lost.log_z == clean.log_z
