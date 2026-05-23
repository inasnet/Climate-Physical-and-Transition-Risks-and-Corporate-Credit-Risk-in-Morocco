"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 7 — Étape 7.2 : RÉGRESSIONS SUR QUANTILES (RQL)           ║
║  τ ∈ {0.10, 0.25, 0.50, 0.75, 0.90}                              ║
║  Question : les effects sont-ils hétérogènes selon le niveau       ║
║  de santé financière des firmes ?                                  ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/table_rql_results.csv
  outputs/figures/fig_rql_coefficients.png
  outputs/figures/fig_rql_vs_ols.png
  outputs/figures/fig_rql_predicted_curves.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, os
warnings.filterwarnings('ignore')

from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

os.makedirs('outputs/tables',  exist_ok=True)
os.makedirs('outputs/figures', exist_ok=True)

df = pd.read_csv('data/panel_final_merged.csv').sort_values(['firm_id', 'year'])

XVARS     = ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon',
             'log_assets', 'leverage', 'liquidity', 'roa']
Y_COL     = 'zscore'
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
LABELS_Q  = {0.10: 'Distress',  0.25: 'Vulnerable',
             0.50: 'Median',   0.75: 'Healthy', 0.90: 'Very healthy'}

# ─── Construction matrice X (avec dummies FE) ────────────────────────────────
df_c = df[XVARS + [Y_COL, 'firm_id', 'year']].dropna().copy()
fd   = pd.get_dummies(df_c['firm_id'], prefix='f', drop_first=True).astype(float)
yd   = pd.get_dummies(df_c['year'],    prefix='y', drop_first=True).astype(float)
df_a = pd.concat([df_c.reset_index(drop=True), fd, yd], axis=1)

X_cols  = XVARS + list(fd.columns) + list(yd.columns)
X_np    = add_constant(df_a[X_cols].astype(float)).values
y_np    = df_a[Y_COL].astype(float).values
X_names = ['const'] + X_cols
vidx    = {v: i for i, v in enumerate(X_names)}  # name → index numpy

print("=" * 65)
print("PHASE 7 — RÉGRESSIONS SUR QUANTILES (RQL)")
print("=" * 65)
print(f"  Obs={len(y_np)}  Firmes={df_c['firm_id'].nunique()}  Years={df_c['year'].nunique()}")

# ─── Estimation ───────────────────────────────────────────────────────────────
rp, rb, rv, rc = {}, {}, {}, {}   # params, bse, pvalues, conf_int
for q in QUANTILES:
    r = QuantReg(y_np, X_np).fit(q=q, max_iter=3000, p_tol=1e-5)
    rp[q] = r.params;  rb[q] = r.bse
    rv[q] = r.pvalues; rc[q] = r.conf_int()
    print(f"  Q{int(q*100):02d} estimé ✓")

ols_r  = OLS(y_np, X_np).fit()
ols_p  = ols_r.params
ols_ci = ols_r.conf_int()

# ─── Tableau synthèse ─────────────────────────────────────────────────────────
focus = {
    'spei12_mean'      : 'SPEI-12 (H1)',
    'carbon_burden_mid': 'CO2 burden (H2)',
    'spei_x_carbon'    : 'Interaction H3',
    'log_assets'       : 'Size',
    'leverage'         : 'Leverage',
    'roa'              : 'ROA',
}

print(f"\n  {'Variable':<28} | Q10      Q25      Q50      Q75      Q90")
print("  " + "-" * 75)

rows_exp = []
for var, lbl in focus.items():
    if var not in vidx:
        continue
    i    = vidx[var]
    vals = []
    row  = {'Variable': lbl}
    for q in QUANTILES:
        c   = rp[q][i];  p = rv[q][i];  se = rb[q][i]
        sig = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else '   '
        vals.append(f"{c:+7.3f}{sig}")
        row[f'Q{int(q*100)}_coef'] = round(c, 4)
        row[f'Q{int(q*100)}_se']   = round(se, 4)
        row[f'Q{int(q*100)}_p']    = round(p, 4)
    print(f"  {lbl:<28} | {'  '.join(vals)}")
    rows_exp.append(row)

pd.DataFrame(rows_exp).to_csv('outputs/tables/table_rql_results.csv', index=False)
print("\n  *** p<0.01  ** p<0.05  * p<0.10")

# ─── Pseudo-R² de Koenker-Machado ─────────────────────────────────────────────
print("\n  Pseudo-R² de Koenker-Machado :")
def rho_fn(u, q):
    return u * (q - (u < 0).astype(float))

for q in QUANTILES:
    res_r = y_np - X_np @ rp[q]
    base  = y_np - np.quantile(y_np, q)
    V1    = rho_fn(res_r, q).sum()
    V0    = rho_fn(base,  q).sum()
    R1    = 1 - V1 / V0 if V0 != 0 else np.nan
    print(f"  Q{int(q*100):02d} : {R1:.4f}")

q_x      = [q * 100 for q in QUANTILES]
colors_5 = ['#C0392B', '#E67E22', '#27AE60', '#2980B9', '#8E44AD']

# ─── Figure 1 — Coefficients RQL par variable climate ─────────────────────
clim = [('spei12_mean',       'SPEI-12 (H1)',           '#1A5276'),
        ('carbon_burden_mid', 'CO2 burden (H2)',          '#7B241C'),
        ('spei_x_carbon',     'SPEI×CO2 interaction (H3)','#1D6A4A')]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Quantile regressions (QR) — heterogeneity of climate effects\n'
             'Panel 41 firms CSE | 2019-2024', fontsize=13, fontweight='bold')

for ax, (var, title, col) in zip(axes, clim):
    if var not in vidx:
        continue
    i      = vidx[var]
    coefs  = [rp[q][i] for q in QUANTILES]
    lo95   = [rc[q][i, 0] for q in QUANTILES]
    hi95   = [rc[q][i, 1] for q in QUANTILES]
    lo90   = [rp[q][i] - 1.645 * rb[q][i] for q in QUANTILES]
    hi90   = [rp[q][i] + 1.645 * rb[q][i] for q in QUANTILES]
    pvs    = [rv[q][i] for q in QUANTILES]
    ols_c  = ols_p[i]

    ax.fill_between(q_x, lo95, hi95, alpha=0.12, color=col, label='95% CI')
    ax.fill_between(q_x, lo90, hi90, alpha=0.22, color=col, label='90% CI')
    ax.plot(q_x, coefs, 'o-', color=col, lw=2.5, ms=9, zorder=5, label='RQL')
    ax.axhline(ols_c, color='#E74C3C', lw=2, ls='-', alpha=0.8,
               label=f'OLS = {ols_c:+.2f}')
    ax.axhspan(ols_ci[i, 0], ols_ci[i, 1], alpha=0.07, color='red')
    ax.axhline(0, color='black', lw=1, ls='--', alpha=0.5)
    for qv, c, p in zip(q_x, coefs, pvs):
        ann = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''
        if ann:
            ax.annotate(ann, (qv, c), textcoords='offset points',
                        xytext=(0, 10), ha='center', fontsize=11,
                        color='darkred', fontweight='bold')
    ax.set_xticks(q_x)
    ax.set_xticklabels([f"Q{int(q*100)}\n{LABELS_Q[q]}" for q in QUANTILES], fontsize=9)
    ax.set_xlabel('Z-score quantile', fontsize=10)
    ax.set_ylabel('Coefficient', fontsize=10)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/fig_rql_coefficients.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── Figure 2 — RQL vs OLS (grille 2×3) ──────────────────────────────────────
fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10))
fig2.suptitle('QR vs OLS comparison — all coefficients\n'
              '(Red = OLS + 95% CI | Blue = QR + 95% CI)',
              fontsize=13, fontweight='bold')
axes2 = axes2.flatten()

for ai, (var, lbl) in enumerate(focus.items()):
    ax = axes2[ai]
    if var not in vidx:
        ax.axis('off');  continue
    i     = vidx[var]
    coefs = [rp[q][i] for q in QUANTILES]
    lo95  = [rc[q][i, 0] for q in QUANTILES]
    hi95  = [rc[q][i, 1] for q in QUANTILES]
    pvs   = [rv[q][i] for q in QUANTILES]

    ax.fill_between(q_x, lo95, hi95, alpha=0.18, color='#2980B9')
    ax.plot(q_x, coefs, 's-', color='#1F4E79', lw=2.2, ms=8, label='RQL', zorder=5)
    ax.axhline(ols_p[i], color='#E74C3C', lw=2, ls='-',
               label=f'OLS ({ols_p[i]:+.3f})')
    ax.axhline(ols_ci[i, 0], color='#E74C3C', lw=1, ls=':', alpha=0.5)
    ax.axhline(ols_ci[i, 1], color='#E74C3C', lw=1, ls=':', alpha=0.5)
    ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.4)
    for qv, c, p in zip(q_x, coefs, pvs):
        ann = '***' if p < 0.01 else '**' if p < 0.05 else ''
        if ann:
            ax.annotate(ann, (qv, c), textcoords='offset points',
                        xytext=(0, 8), ha='center', fontsize=10,
                        color='navy', fontweight='bold')
    ax.set_xticks(q_x)
    ax.set_xticklabels([f'Q{int(q*100)}' for q in QUANTILES], fontsize=9)
    ax.set_title(lbl, fontsize=11, fontweight='bold')
    ax.set_xlabel('Quantile', fontsize=9);  ax.set_ylabel('Coefficient', fontsize=9)
    ax.legend(fontsize=8);  ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/fig_rql_vs_ols.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── Figure 3 — Courbes prédites ──────────────────────────────────────────────
X_mean_np = X_np.mean(axis=0)
fig3, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 6))
fig3.suptitle('Predicted quantile curves — QR\n'
              'Impact of carbon burden and drought',
              fontsize=13, fontweight='bold')

carbon_range = np.linspace(df['carbon_burden_mid'].min(),
                            df['carbon_burden_mid'].max(), 100)
ci_c = vidx['carbon_burden_mid']

for q, cq in zip(QUANTILES, colors_5):
    pred = []
    for cv in carbon_range:
        xp = X_mean_np.copy();  xp[ci_c] = cv
        pred.append(float(rp[q] @ xp))
    ax_a.plot(carbon_range, pred, color=cq, lw=2.5,
              label=f'Q{int(q*100)} {LABELS_Q[q]}')
ax_a.set_xlabel('Carbon burden (50$/tCO2)', fontsize=11)
ax_a.set_ylabel('Predicted Z-score', fontsize=11)
ax_a.set_title('A. Carbon effect by quantile', fontsize=11, fontweight='bold')
ax_a.legend(fontsize=9);  ax_a.grid(True, alpha=0.3)

spei_range = np.linspace(df['spei12_mean'].min(), df['spei12_mean'].max(), 100)
si = vidx['spei12_mean'];  sxi = vidx['spei_x_carbon']
cb_mean = X_mean_np[ci_c]

for q, cq in zip(QUANTILES, colors_5):
    pred = []
    for sv in spei_range:
        xp = X_mean_np.copy()
        xp[si] = sv;  xp[sxi] = sv * cb_mean
        pred.append(float(rp[q] @ xp))
    ax_b.plot(spei_range, pred, color=cq, lw=2.5,
              label=f'Q{int(q*100)} {LABELS_Q[q]}')
ax_b.axvline(-1, color='gray', ls=':', lw=2, alpha=0.7, label='Moderate drought')
ax_b.axvline(-2, color='gray', ls='--', lw=2, alpha=0.7, label='Severe drought')
ax_b.set_xlabel('Annual SPEI-12', fontsize=11)
ax_b.set_ylabel('Predicted Z-score', fontsize=11)
ax_b.set_title('B. SPEI effect by quantile', fontsize=11, fontweight='bold')
ax_b.legend(fontsize=9);  ax_b.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/fig_rql_predicted_curves.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n✅  outputs/tables/table_rql_results.csv")
print("✅  outputs/figures/fig_rql_coefficients.png")
print("✅  outputs/figures/fig_rql_vs_ols.png")
print("✅  outputs/figures/fig_rql_predicted_curves.png")
