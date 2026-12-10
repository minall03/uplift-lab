import numpy as np
from sklearn.ensemble import GradientBoostingRegressor as GBR, GradientBoostingClassifier as GBC

def _m(): return GBR(n_estimators=150, max_depth=3, learning_rate=.05, subsample=.8, random_state=0)

def s_learner(X, t, y, Xn):
    m = _m().fit(np.c_[X, t], y); return m.predict(np.c_[Xn, np.ones(len(Xn))]) - m.predict(np.c_[Xn, np.zeros(len(Xn))])

def t_learner(X, t, y, Xn):
    return _m().fit(X[t == 1], y[t == 1]).predict(Xn) - _m().fit(X[t == 0], y[t == 0]).predict(Xn)

def x_learner(X, t, y, Xn, p=None):
    p = t.mean() if p is None else p
    m1, m0 = _m().fit(X[t == 1], y[t == 1]), _m().fit(X[t == 0], y[t == 0])
    d1 = y[t == 1] - m0.predict(X[t == 1]); d0 = m1.predict(X[t == 0]) - y[t == 0]
    tau1, tau0 = _m().fit(X[t == 1], d1), _m().fit(X[t == 0], d0)
    return (1 - p) * tau1.predict(Xn) + p * tau0.predict(Xn)

LEARNERS = {"S-learner": s_learner, "T-learner": t_learner, "X-learner": x_learner}

def qini_curve(score, t, y, n=50):
    """Incremental outcome gained by treating the top-k% by score, vs treating everyone (randomised data)."""
    o = np.argsort(-score); t, y = t[o], y[o]; N = len(y); fr = np.linspace(0, 1, n + 1); out = []
    ct, cc = np.cumsum(t), np.cumsum(1 - t); yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    for f in fr:
        k = int(f * N)
        if k == 0: out.append(0.0); continue
        r = yt[k - 1] / max(ct[k - 1], 1) - yc[k - 1] / max(cc[k - 1], 1); out.append(r * k)
    return fr, np.array(out)

def qini_auc(score, t, y):
    fr, q = qini_curve(score, t, y); rand = q[-1] * fr
    return float(np.trapezoid(q - rand, fr))

def bootstrap_ci(fn, *arrs, B=100, seed=0):
    r = np.random.default_rng(seed); n = len(arrs[0]); v = [fn(*[a[i] for a in arrs]) for i in (r.integers(0, n, n) for _ in range(B))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
