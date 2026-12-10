import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from uplift.models import LEARNERS, qini_curve, qini_auc, bootstrap_ci
R = {}
# ---------- 1. simulation with KNOWN individual effects: can each learner recover them? ----------
def sim(n, seed, rct=True):
    r = np.random.default_rng(seed); X = r.normal(size=(n, 5))
    tau = 2 * (X[:, 0] > 0) + X[:, 1]                       # true heterogeneous effect (mean 1, sd ~1.4)
    base = X[:, 2] + .5 * X[:, 3] ** 2
    t = r.binomial(1, .5 if rct else 1 / (1 + np.exp(-X[:, 2])), n); y = base + tau * t + r.normal(size=n)
    return X, t, y, tau
res = []
for n in (1000, 5000, 20000):
    Xtr, ttr, ytr, _ = sim(n, 1); Xte, tte, yte, taute = sim(20000, 2)
    for name, f in LEARNERS.items():
        p = f(Xtr, ttr, ytr, Xte); res.append(dict(n=n, learner=name, rmse_vs_true_effect=round(float(np.sqrt(np.mean((p - taute) ** 2))), 3),
                                                      corr=round(float(np.corrcoef(p, taute)[0, 1]), 3), qini_auc=round(qini_auc(p, tte, yte), 1)))
    res.append(dict(n=n, learner="oracle (true effect)", rmse_vs_true_effect=0.0, corr=1.0, qini_auc=round(qini_auc(taute, tte, yte), 1)))
    res.append(dict(n=n, learner="constant ATE (no targeting)", rmse_vs_true_effect=round(float(np.std(taute)), 3), corr=0.0, qini_auc=0.0))
sim_df = pd.DataFrame(res); sim_df.to_csv("results/simulation.csv", index=False); print(sim_df.to_string(index=False)); R["simulation"] = res
# ---------- 2. real RCT: NSW job training (earnings 1978), out-of-sample Qini ----------
d = pd.read_csv("data/nsw_mixtape.csv"); d = d[d.data_id.str.contains("Dehejia")]
F = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"]; X = d[F].values.astype(float); t = d.treat.values; y = d.re78.values
r = np.random.default_rng(0); folds = r.integers(0, 5, len(d)); scores = {k: np.zeros(len(d)) for k in LEARNERS}
for k in range(5):
    tr, te = folds != k, folds == k
    for name, f in LEARNERS.items(): scores[name][te] = f(X[tr], t[tr], y[tr], X[te])      # out-of-fold scores only
ate = y[t == 1].mean() - y[t == 0].mean(); out = dict(n=len(d), ate=round(float(ate), 0), arms=[int(t.sum()), int((1 - t).sum())], learners={})
for name, s in scores.items():
    a = qini_auc(s, t, y); lo, hi = bootstrap_ci(lambda s_, t_, y_: qini_auc(s_, t_, y_), s, t, y, B=200)
    out["learners"][name] = dict(qini_auc=round(a), ci95=[round(lo), round(hi)])
rs = np.random.default_rng(1).normal(size=len(d)); a = qini_auc(rs, t, y); out["learners"]["random score"] = dict(qini_auc=round(a))
top = {}
for name, s in scores.items():
    m = s >= np.quantile(s, .5); top[name] = dict(top_half_effect=round(float(y[m & (t == 1)].mean() - y[m & (t == 0)].mean())), bottom_half_effect=round(float(y[~m & (t == 1)].mean() - y[~m & (t == 0)].mean())))
out["top_vs_bottom_half"] = top; R["nsw"] = out; print(json.dumps(out, indent=1))
json.dump(R, open("results/summary.json", "w"), indent=1, default=float)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); sub = sim_df[sim_df.learner.isin(LEARNERS)]
for name in LEARNERS: s_ = sub[sub.learner == name]; ax[0].plot(s_.n, s_.rmse_vs_true_effect, marker="o", label=name)
ax[0].set_xscale("log"); ax[0].set_xlabel("training size"); ax[0].set_ylabel("RMSE of effect estimate"); ax[0].legend(); ax[0].set_title("Simulation: recovering known effects")
for name, s in scores.items(): fr, q = qini_curve(s, t, y); ax[1].plot(fr, q, label=name)
ax[1].plot([0, 1], [0, q[-1]], "k--", label="treat at random"); ax[1].set_xlabel("share treated (highest predicted uplift first)"); ax[1].set_ylabel("incremental earnings ($)"); ax[1].set_title("NSW RCT: Qini curves (out-of-fold)"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("results/overview.png", dpi=150)
