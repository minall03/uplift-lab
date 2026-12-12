import numpy as np
from uplift.models import bootstrap_ci, qini_auc, x_learner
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
