"""Sensitivity power analysis for the sample size (minimum detectable effects).

Minimum detectable effects at 80% power, two-sided alpha 0.05, for n participants per group:
  * Spearman/Pearson correlation within the MDD group (n participants): pingouin.power_corr (Fisher-z
    approximation, validated against R's pwr.r.test), cross-checked with the closed form
    rho_min = tanh((z_{1-alpha/2} + z_{power}) / sqrt(n - 3)).
  * Two-sample comparison MDD vs HC (n per group): statsmodels TTestIndPower (noncentral t),
    cross-checked with pingouin.power_ttest2n.
Run:  uv run python analysis/power_sensitivity.py
"""
import numpy as np
from scipy import stats
import pingouin as pg
from statsmodels.stats.power import TTestIndPower

ALPHA, POWER = 0.05, 0.80
z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)

print(f"two-sided alpha = {ALPHA}, target power = {POWER}")
print(f"{'n/group':>8} {'rho_min (pingouin)':>19} {'rho_min (closed form)':>22} {'power at rho=0.6':>17} {'d_min (statsmodels)':>20} {'d_min (pingouin)':>17}")
ok = True
for n in (19, 20):
    r_pg = pg.power_corr(n=n, power=POWER, alpha=ALPHA)
    r_cf = np.tanh(z / np.sqrt(n - 3))
    p06 = pg.power_corr(r=0.6, n=n, alpha=ALPHA)
    d_sm = TTestIndPower().solve_power(nobs1=n, ratio=1.0, alpha=ALPHA, power=POWER, alternative="two-sided")
    d_pg = pg.power_ttest2n(nx=n, ny=n, power=POWER, alpha=ALPHA, alternative="two-sided")
    ok &= abs(r_pg - r_cf) < 0.01 and abs(d_sm - d_pg) < 0.01
    print(f"{n:>8} {r_pg:>19.3f} {r_cf:>22.3f} {p06:>17.2f} {d_sm:>20.3f} {d_pg:>17.3f}")
print("cross-checks agree within 0.01:", ok)
raise SystemExit(0 if ok else 1)
