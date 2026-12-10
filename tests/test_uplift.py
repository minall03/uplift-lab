import numpy as np
from uplift.models import qini_auc, x_learner
def test_perfect_score_beats_random_in_qini():
    r = np.random.default_rng(0); n = 6000; tau = (r.random(n) < .3) * 2.0; t = r.binomial(1, .5, n); y = tau * t + r.normal(size=n)
    assert qini_auc(tau, t, y) > 5 * abs(qini_auc(r.normal(size=n), t, y)) 
def test_xlearner_recovers_sign():
    r = np.random.default_rng(1); n = 4000; X = r.normal(size=(n, 2)); t = r.binomial(1, .5, n); y = 2 * (X[:, 0] > 0) * t + r.normal(size=n)
    p = x_learner(X, t, y, X); assert p[X[:, 0] > 0].mean() > p[X[:, 0] <= 0].mean() + 1
