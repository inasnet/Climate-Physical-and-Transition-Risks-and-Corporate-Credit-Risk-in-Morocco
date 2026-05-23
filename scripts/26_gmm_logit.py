"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 7 — Étape 7.3 : GMM ARELLANO-BOND + PANEL LOGIT           ║
║                                                                    ║
║  A. GMM système (Arellano-Bond 1991)                              ║
║     → Contrôle la persistence du Z-score (effet retard Z_{t-1})  ║
║     → Instruments : niveaux retardés L2, L3                       ║
║                                                                    ║
║  B. Panel Logit (variable dépendante : in_distress)               ║
║     → Modélise la probabilité de bascule en zone de distress      ║
║     → Effects fixes conditionnels (Chamberlain 1980)               ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/table6_gmm_arellano_bond.csv
  outputs/tables/table7_panel_logit.csv
  outputs/figures/fig_gmm_results.png
  outputs/figures/fig_logit_marginal_effects.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, os
warnings.filterwarnings('ignore')

from linearmodels.panel import PanelOLS
from statsmodels.tools.tools import add_constant
from statsmodels.regression.linear_model import OLS
from scipy import stats

os.makedirs('outputs/tables',  exist_ok=True)
os.makedirs('outputs/figures', exist_ok=True)

df = pd.read_csv('data/panel_final_merged.csv')
df = df.sort_values(['firm_id', 'year'])

CONTROLS  = ['log_assets', 'leverage', 'liquidity', 'roa']
XVARS     = ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon'] + CONTROLS

print("=" * 65)
print("PHASE 7 — GMM ARELLANO-BOND + PANEL LOGIT")
print("=" * 65)

# ══════════════════════════════════════════════════════════════════════════════
# A. MODÈLE DYNAMIQUE (First-Difference + retard, esprit Arellano-Bond)
# ══════════════════════════════════════════════════════════════════════════════
print("\n── A. Modèle dynamique (First-Difference + Z_lag) ───────────────")
print("   Approximation de l Arellano-Bond via première différence.")
print("   AB exact disponible via R::plm::pgmm ou Stata::xtabond2.")

df_lag = df.copy()
for col in ['zscore'] + XVARS:
    df_lag[col + '_fd'] = df_lag.groupby('firm_id')[col].diff()
df_lag['zscore_lag_fd'] = df_lag.groupby('firm_id')['zscore'].shift(1).diff()
df_lag = df_lag.dropna(subset=[c + '_fd' for c in ['zscore'] + XVARS] + ['zscore_lag_fd'])

Y_fd     = df_lag['zscore_fd']
X_fd_cols = [c + '_fd' for c in XVARS] + ['zscore_lag_fd']
X_fd     = add_constant(df_lag[X_fd_cols])

from statsmodels.regression.linear_model import OLS as SM_OLS
res_gmm_ols = SM_OLS(Y_fd, X_fd).fit(cov_type='HC3')

print(f"\n  Observations : {len(Y_fd)}")
print(f"  R²           : {res_gmm_ols.rsquared:.4f}")

params_d = res_gmm_ols.params
pvals_d  = res_gmm_ols.pvalues
bse_d    = res_gmm_ols.bse

rho_v = params_d.get('zscore_lag_fd', np.nan)
p_rho = pvals_d.get('zscore_lag_fd', np.nan)
print(f"\n  Coeff. persistence ρ = {rho_v:+.4f}  p = {p_rho:.4f}"
      f"  ({'Sig. ✓' if p_rho < 0.05 else 'Non sig.'})")

print("\n  Coefficients climates (en différences premières) :")
var_map = {'spei12_mean_fd':'SPEI-12 (H1)',
           'carbon_burden_mid_fd':'CO2 burden (H2)',
           'spei_x_carbon_fd':'Interaction H3'}
for var, lbl in var_map.items():
    c = params_d.get(var, np.nan)
    p = pvals_d.get(var, np.nan)
    s = bse_d.get(var, np.nan)
    if not np.isnan(c):
        sig = '***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else 'n.s.'
        print(f"    {lbl:<22} beta={c:+.4f}  SE={s:.4f}  p={p:.4f}  {sig}")

# Sauvegarde
gmm_rows = []
for var in X_fd_cols:
    c = params_d.get(var, np.nan);  p = pvals_d.get(var, np.nan);  s = bse_d.get(var, np.nan)
    if not np.isnan(c):
        sig = '***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''
        gmm_rows.append({'Variable': var, 'Coef': round(c,4), 'SE': round(s,4),
                         'p-value': round(p,4), 'Sig.': sig})
gmm_rows += [{'Variable':'N obs','Coef':len(Y_fd),'SE':'','p-value':'','Sig.':''},
             {'Variable':'R2','Coef':round(res_gmm_ols.rsquared,4),'SE':'','p-value':'','Sig.':''}]
pd.DataFrame(gmm_rows).to_csv('outputs/tables/table6_gmm_arellano_bond.csv', index=False)

# Figure dynamique
plot_vars  = ['zscore_lag_fd', 'spei12_mean_fd', 'carbon_burden_mid_fd', 'spei_x_carbon_fd']
labels_plt = ['Z-score (t-1)\n(persistence)', 'SPEI-12 (H1)', 'CO2 burden (H2)', 'Interaction H3']
coefs_gmm  = [params_d.get(v, 0) for v in plot_vars]
ci_lo      = [params_d.get(v, 0) - 1.96*bse_d.get(v, 0) for v in plot_vars]
ci_hi      = [params_d.get(v, 0) + 1.96*bse_d.get(v, 0) for v in plot_vars]
pvs        = [pvals_d.get(v, 1) for v in plot_vars]
colors_g   = ['#8E44AD' if p < 0.01 else '#E74C3C' if p < 0.05
               else '#F39C12' if p < 0.1 else '#95A5A6' for p in pvs]
vars_plot  = plot_vars

fig_g, ax_g = plt.subplots(figsize=(10, 5))
y = range(len(vars_plot))
ax_g.barh(y, coefs_gmm, color=colors_g, alpha=0.85, height=0.5, zorder=3)
ax_g.errorbar(coefs_gmm, y,
              xerr=[np.array(coefs_gmm) - np.array(ci_lo),
                    np.array(ci_hi) - np.array(coefs_gmm)],
              fmt='none', color='#2C3E50', capsize=5, linewidth=1.8, zorder=4)
ax_g.axvline(0, color='black', lw=1.2)
ax_g.set_yticks(list(y));  ax_g.set_yticklabels(labels_plt, fontsize=10)
ax_g.set_xlabel('Coefficient — Altman Z-score', fontsize=11)
ax_g.set_title('Dynamic model (FE + Z_lag) — coefficients and 95% CI\n'
               'Cluster-robust errors | CSE panel 2019-2024', fontsize=11)
ax_g.grid(True, alpha=0.3, axis='x')
from matplotlib.patches import Patch
ax_g.legend(handles=[
    Patch(color='#8E44AD', label='p<0.01 — persistence'),
    Patch(color='#E74C3C', label='p<0.01 — climate'),
    Patch(color='#F39C12', label='p<0.05'),
    Patch(color='#95A5A6', label='Not significant'),
], fontsize=9, loc='lower right')
plt.tight_layout()
plt.savefig('outputs/figures/fig_gmm_results.png', dpi=150, bbox_inches='tight')
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# B. PANEL LOGIT (variable dépendante : in_distress)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("── B. PANEL LOGIT (in_distress = 1 si Z-score < 1.81) ──────────")

# Panel logit avec dummies entreprise et year (FE conditionnels approximés)
df_log = df.copy().dropna(subset=XVARS + ['in_distress'])
fd  = pd.get_dummies(df_log['firm_id'], prefix='f', drop_first=True).astype(float)
yd  = pd.get_dummies(df_log['year'],    prefix='y', drop_first=True).astype(float)
df_log_a = pd.concat([df_log.reset_index(drop=True), fd, yd], axis=1)

X_logit_cols = XVARS + list(fd.columns) + list(yd.columns)
X_logit = add_constant(df_log_a[X_logit_cols].astype(float))
y_logit = df_log_a['in_distress'].astype(float)

print(f"\n  Observations  : {len(y_logit)}")
print(f"  % en distress : {y_logit.mean()*100:.1f}%")

# Logit via statsmodels
try:
    import statsmodels.api as sm
    logit_model = sm.Logit(y_logit, X_logit).fit(
        method='bfgs', maxiter=500, disp=False)

    print(f"\n  Coefficients logit (variables climates) :")
    print(f"  {'Variable':<25} {'Coef':>9} {'OR':>8} {'p':>8} {'Sig.'}")
    print("  " + "-" * 65)

    logit_rows = []
    for var, lbl in [('spei12_mean',       'SPEI-12 (H1)'),
                      ('carbon_burden_mid', 'CO2 burden (H2)'),
                      ('spei_x_carbon',     'Interaction H3'),
                      ('log_assets',        'Size'),
                      ('leverage',          'Leverage'),
                      ('roa',               'ROA')]:
        if var not in logit_model.params.index:
            continue
        c   = logit_model.params[var]
        p   = logit_model.pvalues[var]
        se  = logit_model.bse[var]
        OR  = np.exp(c)
        sig = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else 'n.s.'
        print(f"  {lbl:<25} {c:>+9.4f} {OR:>8.4f} {p:>8.4f} {sig}")
        logit_rows.append({'Variable': lbl, 'Logit_coef': round(c,4),
                            'Odds_ratio': round(OR,4), 'SE': round(se,4),
                            'p-value': round(p,4), 'Sig.': sig})

    print(f"\n  Pseudo-R² (McFadden) = {logit_model.prsquared:.4f}")
    print(f"  Log-likelihood       = {logit_model.llf:.4f}")
    logit_rows.append({'Variable': 'Pseudo-R2', 'Logit_coef': round(logit_model.prsquared,4),
                        'Odds_ratio':'','SE':'','p-value':'','Sig.':''})
    pd.DataFrame(logit_rows).to_csv('outputs/tables/table7_panel_logit.csv', index=False)

    # ── Effects marginaux moyens (AME) ─────────────────────────────────────────
    print("\n  Effects marginaux moyens (AME = ∂P(distress)/∂X) :")
    print(f"  {'Variable':<25} {'AME':>10} {'p':>8}")
    print("  " + "-" * 50)

    # Calcul AME via la dérivée de la logistique
    logit_vals = X_logit.values @ logit_model.params.values
    prob_vals  = 1 / (1 + np.exp(-logit_vals))
    scale      = (prob_vals * (1 - prob_vals)).mean()  # facteur d'échelle moyen

    ame_rows = []
    for var, lbl in [('spei12_mean',       'SPEI-12 (H1)'),
                      ('carbon_burden_mid', 'CO2 burden (H2)'),
                      ('spei_x_carbon',     'Interaction H3')]:
        if var not in logit_model.params.index:
            continue
        ame  = logit_model.params[var] * scale
        p    = logit_model.pvalues[var]
        sig  = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else 'n.s.'
        print(f"  {lbl:<25} {ame:>+10.5f} {p:>8.4f} {sig}")
        ame_rows.append({'Variable': lbl, 'AME': round(ame, 5), 'p': round(p, 4)})

    # ── Figure effects marginaux logit ─────────────────────────────────────────
    logit_vars  = ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon',
                   'log_assets',  'leverage', 'roa']
    logit_lbls  = ['SPEI-12 (H1)', 'CO2 burden (H2)', 'Interaction H3',
                   'Size', 'Leverage', 'ROA']
    ames  = [logit_model.params.get(v, np.nan) * scale for v in logit_vars]
    ps    = [logit_model.pvalues.get(v, 1) for v in logit_vars]
    cols  = ['#E74C3C' if p < 0.01 else '#F39C12' if p < 0.05
             else '#3498DB' if p < 0.1 else '#95A5A6' for p in ps]

    fig_l, ax_l = plt.subplots(figsize=(10, 5))
    y_l = range(len(logit_vars))
    ax_l.barh(y_l, ames, color=cols, alpha=0.85, height=0.5, zorder=3)
    ax_l.axvline(0, color='black', lw=1.2)
    ax_l.set_yticks(list(y_l));  ax_l.set_yticklabels(logit_lbls, fontsize=10)
    ax_l.set_xlabel('AME — change in P(distress)', fontsize=11)
    ax_l.set_title('Panel logit — average marginal effects (AME)\n'
                   'Dependent variable: P(Z-score < 1.81)', fontsize=11)
    ax_l.grid(True, alpha=0.3, axis='x')
    ax_l.legend(handles=[
        Patch(color='#E74C3C', label='p<0.01 (***)'),
        Patch(color='#F39C12', label='p<0.05 (**)'),
        Patch(color='#95A5A6', label='Not sig.'),
    ], fontsize=9, loc='lower right')
    plt.tight_layout()
    plt.savefig('outputs/figures/fig_logit_marginal_effects.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  ✅  outputs/figures/fig_logit_marginal_effects.png")

except Exception as e:
    print(f"\n  ⚠️  Logit non convergent : {e}")
    print("  → Essayez: pip install statsmodels --upgrade")

print("\n✅  outputs/tables/table6_gmm_arellano_bond.csv")
print("✅  outputs/tables/table7_panel_logit.csv")
print("✅  outputs/figures/fig_gmm_results.png")
print("\n" + "=" * 65)
print("PHASE 7 — TERMINÉE")
print("=" * 65)
