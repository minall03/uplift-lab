import numpy as np
import pytest
from uplift.models import bootstrap_ci, half_effects, qini_auc, qini_curve, x_learner
def test_perfect_score_beats_random_in_qini():
    r = np.random.default_rng(0); n = 6000; tau = (r.random(n) < .3) * 2.0; t = r.binomial(1, .5, n); y = tau * t + r.normal(size=n)
    assert qini_auc(tau, t, y) > 5 * abs(qini_auc(r.normal(size=n), t, y)) 
def test_xlearner_recovers_sign():
    r = np.random.default_rng(1); n = 4000; X = r.normal(size=(n, 2)); t = r.binomial(1, .5, n); y = 2 * (X[:, 0] > 0) * t + r.normal(size=n)
    p = x_learner(X, t, y, X); assert p[X[:, 0] > 0].mean() > p[X[:, 0] <= 0].mean() + 1
def test_bootstrap_ci_is_seeded_and_resamples_arrays_together():
    x = np.random.default_rng(2).normal(5, 1, 500)
    lo, hi = bootstrap_ci(np.mean, x, B=200)
    assert lo < x.mean() < hi and (lo, hi) == bootstrap_ci(np.mean, x, B=200)
    assert bootstrap_ci(lambda a, b: np.mean(b - 2 * a), x, 2 * x, B=50) == (0.0, 0.0)   # rows stay paired

def _trial(n=400, seed=0):
    r = np.random.default_rng(seed); t = r.binomial(1, .5, n); return r, t, r.normal(size=n) + 2 * t

def test_constant_score_has_no_ranking_gain_in_any_row_order():
    r, t, y = _trial(); n = len(y)
    for o in (np.arange(n), np.argsort(-t, kind="stable"), np.argsort(t, kind="stable"), r.permutation(n)):
        fr, q = qini_curve(np.zeros(n), t[o], y[o])
        np.testing.assert_allclose(q, q[-1] * fr, atol=1e-9)
        assert qini_auc(np.zeros(n), t[o], y[o]) == pytest.approx(0, abs=1e-9)

def test_tied_scores_give_the_same_curve_after_shuffling():
    r, t, y = _trial(); score = r.integers(0, 4, len(y)).astype(float); o = r.permutation(len(y))
    np.testing.assert_allclose(qini_curve(score, t, y)[1], qini_curve(score[o], t[o], y[o])[1], atol=1e-9)

def test_prefix_missing_an_arm_reports_no_made_up_gain():
    t = np.r_[np.ones(200), np.zeros(200)].astype(int); y = np.full(400, 5.0)      # treatment does nothing
    np.testing.assert_allclose(qini_curve(np.arange(400, 0, -1.0), t, y)[1], 0)    # top half is all treated

def test_single_arm_data_is_rejected_and_single_arm_half_is_none():
    for arm in (0, 1):
        with pytest.raises(ValueError):
            qini_auc(np.arange(10.0), np.full(10, arm), np.ones(10))
    top, bottom = half_effects(np.r_[np.ones(5), np.zeros(5)], np.r_[np.ones(5), np.zeros(5)].astype(int), np.ones(10))
    assert top is None and bottom is None
