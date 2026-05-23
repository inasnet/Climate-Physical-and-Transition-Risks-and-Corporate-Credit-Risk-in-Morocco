"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 6 — Étape 6.1 : EFFETS FIXES DOUBLE (entreprise + year)  ║
║  Hypothèses H1 (SPEI), H2 (taxe carbone), H3 (interaction)       ║
║  Panel : 41 entreprises CSE | 2019-2024                           ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/table2_fe_models.xlsx
  outputs/tables/table2_fe_models.csv
  outputs/figures/fig_fe_coefficients.png
  data/processed/fe_results_main.csv
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os

from linearmodels.panel import PanelOLS, PooledOLS
from matplotlib.patches import Patch

os.makedirs('outputs/tables',  exist_ok=True)
os.makedirs('outputs/figures', exist_ok=True)
os.makedirs('data/processed',  exist_ok=True)

# ─── Chargement ───────────────────────────────────────────────────────────────
df = pd.read_csv('data/panel_final_merged.csv')
df = df.sort_values(['firm_id', 'year']).set_index(['firm_id', 'year'])

Y        = df['zscore']
CONTROLS = ['log_assets', 'leverage', 'liquidity', 'roa']
XVARS    = ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon'] + CONTROLS

print("=" * 65)
print("PHASE 6 — ESTIMATION PANEL À EFFETS FIXES")
print("=" * 65)
print(f"  Observations : {len(df)}")
print(f"  Entreprises  : {df.index.get_level_values('firm_id').nunique()}")
print(f"  Years       : {df.index.get_level_values('year').min()}–"
      f"{df.index.get_level_values('year').max()}")

# ─── 4 spécifications ─────────────────────────────────────────────────────────
res1 = PooledOLS(Y, df[XVARS]).fit(
    cov_type='clustered', cluster_entity=True)

res2 = PanelOLS(Y, df[XVARS],
                entity_effects=True, time_effects=False).fit(
    cov_type='clustered', cluster_entity=True)

res3 = PanelOLS(Y, df[XVARS],
                entity_effects=True, time_effects=True).fit(
    cov_type='clustered', cluster_entity=True)

res4 = PanelOLS(Y, df[['spei12_mean', 'carbon_burden_mid'] + CONTROLS],
                entity_effects=True, time_effects=True).fit(
    cov_type='clustered', cluster_entity=True)

MODELS = {
    '(1) Pooled OLS'       : res1,
    '(2) Firm FE'          : res2,
    '(3) Two-way FE ★'     : res3,
    '(4) Two-way FE no int.': res4,
}

# ─── Tableau comparatif ───────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("TABLEAU — 4 SPÉCIFICATIONS   (* p<0.10  ** p<0.05  *** p<0.01)")
print("=" * 65)

rows = []
for var in XVARS:
    row = {'Variable': var}
    for name, res in MODELS.items():
        if var in res.params.index:
            c   = res.params[var]
            p   = res.pvalues[var]
            s   = res.std_errors[var]
            sig = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''
            row[name] = f"{c:+.3f}{sig} ({s:.3f})"
        else:
            row[name] = '—'
    rows.append(row)

rows += [
    {'Variable': '─' * 18, **{n: '─' * 10 for n in MODELS}},
    {'Variable': 'R² within',
     **{n: f"{getattr(r,'rsquared_within', r.rsquared):.3f}"
        for n, r in MODELS.items()}},
    {'Variable': 'N observations', **{n: str(r.nobs) for n, r in MODELS.items()}},
    {'Variable': 'Firm FE',
     **{'(1) Pooled OLS':'No','(2) Firm FE':'Yes',
        '(3) Two-way FE ★':'Yes','(4) Two-way FE no int.':'Yes'}},
    {'Variable': 'Year FE',
     **{'(1) Pooled OLS':'No','(2) Firm FE':'No',
        '(3) Two-way FE ★':'Yes','(4) Two-way FE no int.':'Yes'}},
]

comp_df = pd.DataFrame(rows).set_index('Variable')
print(comp_df.to_string())

# ─── Verdicts H1 / H2 / H3 ───────────────────────────────────────────────────
print("\n" + "=" * 65)
print("VERDICTS DES HYPOTHÈSES — MODÈLE PRINCIPAL (3)")
print("=" * 65)

hyps = [
    ('H1 — Risque physique (SPEI)',  'spei12_mean',
     lambda c, p: c > 0 and p < 0.1,
     'β₁ > 0 : SPEI↑ → Z-score↑'),
    ('H2 — Risque transition (CO2)', 'carbon_burden_mid',
     lambda c, p: c < 0 and p < 0.1,
     'β₂ < 0 : charge CO2↑ → Z-score↓'),
    ('H3 — Interaction SPEI×CO2',   'spei_x_carbon',
     lambda c, p: c < 0 and p < 0.1,
     'β₃ < 0 : amplification conjointe'),
]
for label, var, cond, exp in hyps:
    c   = res3.params[var]
    p   = res3.pvalues[var]
    s   = res3.std_errors[var]
    sig = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else 'n.s.'
    verdict = ('✅ CONFIRMÉE' if cond(c, p) else
               '❌ REJETÉE (signe inverse)' if p < 0.1 else
               '⚠️  NON SIGNIFICATIVE')
    print(f"\n  {label}")
    print(f"    Attendu  : {exp}")
    print(f"    Obtenu   : β = {c:+.4f}  SE = {s:.4f}  p = {p:.4f}  {sig}")
    print(f"    Verdict  : {verdict}")

# ─── Figure : coefficients + IC 95% ──────────────────────────────────────────
VARS_PLOT = ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon',
             'log_assets', 'leverage', 'liquidity', 'roa']
LABELS    = ['SPEI-12 (H1)', 'CO2 burden (H2)', 'Interaction\nSPEI×CO2 (H3)',
             'Size', 'Leverage', 'Liquidity', 'ROA']

coefs  = [res3.params[v]                 for v in VARS_PLOT]
ci_lo  = [res3.conf_int().loc[v,'lower'] for v in VARS_PLOT]
ci_hi  = [res3.conf_int().loc[v,'upper'] for v in VARS_PLOT]
pvals  = [res3.pvalues[v]                for v in VARS_PLOT]
colors = ['#E74C3C' if p < 0.01 else '#F39C12' if p < 0.05
          else '#3498DB' if p < 0.1 else '#95A5A6' for p in pvals]

fig, ax = plt.subplots(figsize=(10, 6))
y = range(len(VARS_PLOT))
ax.barh(y, coefs, color=colors, alpha=0.85, height=0.55, zorder=3)
ax.errorbar(coefs, y,
            xerr=[np.array(coefs) - np.array(ci_lo),
                  np.array(ci_hi) - np.array(coefs)],
            fmt='none', color='#2C3E50', capsize=5, linewidth=1.8, zorder=4)
ax.axvline(0, color='black', linewidth=1.2)
ax.set_yticks(list(y));  ax.set_yticklabels(LABELS, fontsize=10)
ax.set_xlabel('Coefficient — effect on Altman Z-score', fontsize=11)
ax.set_title('Two-way fixed effects — coefficients and 95% CI\n'
             'Cluster-robust standard errors (firm level)', fontsize=11)
ax.grid(True, alpha=0.3, axis='x')
ax.legend(handles=[
    Patch(color='#E74C3C', label='p < 0.01 (***)'),
    Patch(color='#F39C12', label='p < 0.05 (**)'),
    Patch(color='#3498DB', label='p < 0.10 (*)'),
    Patch(color='#95A5A6', label='Not significant'),
], fontsize=9, loc='lower right')
plt.tight_layout()
plt.savefig('outputs/figures/fig_fe_coefficients.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── Sauvegardes ─────────────────────────────────────────────────────────────
comp_df.to_excel('outputs/tables/table2_fe_models.xlsx')
comp_df.to_csv('outputs/tables/table2_fe_models.csv')

pd.DataFrame({
    'variable': list(res3.params.index),
    'coef'    : list(res3.params.values),
    'se'      : list(res3.std_errors.values),
    'pvalue'  : list(res3.pvalues.values),
    'ci_lower': list(res3.conf_int()['lower'].values),
    'ci_upper': list(res3.conf_int()['upper'].values),
}).to_csv('data/processed/fe_results_main.csv', index=False)

print("\n✅  outputs/tables/table2_fe_models.xlsx")
print("✅  outputs/figures/fig_fe_coefficients.png")
print("✅  data/processed/fe_results_main.csv")
