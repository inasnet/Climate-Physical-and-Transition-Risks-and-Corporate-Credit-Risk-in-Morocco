"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 6 — Étape 6.3 : TESTS DE ROBUSTESSE                       ║
║  A. Scenarios carbone alternatifs (25$ et 75$)                    ║
║  B. SPEI minimum vs SPEI moyen                                    ║
║  C. Mois de drought (variable binaire)                         ║
║  D. Sous-échantillons sectoriels                                   ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/table3_robustness.xlsx
  outputs/tables/table3_robustness.csv
  outputs/figures/fig_robustness.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, os
warnings.filterwarnings('ignore')
from linearmodels.panel import PanelOLS
from matplotlib.patches import Patch

os.makedirs('outputs/tables',  exist_ok=True)
os.makedirs('outputs/figures', exist_ok=True)

df = pd.read_csv('data/panel_final_merged.csv')
df = df.sort_values(['firm_id', 'year'])
CONTROLS = ['log_assets', 'leverage', 'liquidity', 'roa']

def run_fe(data, y_col, x_cols):
    """Lance EF double — retourne None si impossible."""
    d = data.set_index(['firm_id', 'year'])[x_cols + [y_col]].dropna()
    if len(d) < len(x_cols) + 5 or d.index.get_level_values('firm_id').nunique() < 3:
        return None
    try:
        return PanelOLS(d[y_col], d[x_cols],
                        entity_effects=True, time_effects=True).fit(
            cov_type='clustered', cluster_entity=True)
    except Exception:
        return None

res_main = run_fe(df, 'zscore',
                  ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon'] + CONTROLS)

print("=" * 65)
print("PHASE 6 — TESTS DE ROBUSTESSE")
print("=" * 65)

all_results = {'Main model ($50/tCO₂)': res_main}

# ── A. Scenarios carbone ──────────────────────────────────────────────────────
print("\n── A. Scenarios de taxe carbone ────────────────────────────────")
for label, col in [('$25/tCO₂ (low)',  'carbon_burden_low'),
                   ('$75/tCO₂ (high)', 'carbon_burden_high')]:
    df2 = df.copy()
    df2['spei_x_c'] = df2['spei12_mean'] * df2[col]
    res = run_fe(df2, 'zscore',
                 ['spei12_mean', col, 'spei_x_c'] + CONTROLS)
    if res:
        all_results[label] = res
        c = res.params.get(col, np.nan)
        p = res.pvalues.get(col, np.nan)
        s = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else 'n.s.'
        print(f"  {label:<25}  β_CO2 = {c:+.3f}  {s}")

# ── B. SPEI minimum ───────────────────────────────────────────────────────────
print("\n── B. SPEI minimum vs SPEI moyen ───────────────────────────────")
df_b = df.copy()
df_b['spei_x_c_min'] = df_b['spei12_min'] * df_b['carbon_burden_mid']
res_b = run_fe(df_b, 'zscore',
               ['spei12_min', 'carbon_burden_mid', 'spei_x_c_min'] + CONTROLS)
if res_b:
    all_results['SPEI minimum'] = res_b
    cs = res_b.params.get('spei12_min', np.nan)
    cc = res_b.params.get('carbon_burden_mid', np.nan)
    pc = res_b.pvalues.get('carbon_burden_mid', np.nan)
    print(f"  β_SPEI_min = {cs:+.3f}  |  β_CO2 = {cc:+.3f}  "
          f"({'***' if pc<0.01 else '**' if pc<0.05 else 'n.s.'})")

# ── C. Mois de drought ─────────────────────────────────────────────────────
print("\n── C. Mois de drought (variable binaire agrégée) ─────────────")
df_c = df.copy()
df_c['drought_x_c'] = df_c['drought_months'] * df_c['carbon_burden_mid']
res_c = run_fe(df_c, 'zscore',
               ['drought_months', 'carbon_burden_mid', 'drought_x_c'] + CONTROLS)
if res_c:
    all_results['Drought months'] = res_c
    cd = res_c.params.get('drought_months', np.nan)
    pd_ = res_c.pvalues.get('drought_months', np.nan)
    print(f"  β_drought_months = {cd:+.4f}  p = {pd_:.4f}")

# ── D. Sous-échantillons sectoriels ───────────────────────────────────────────
print("\n── D. Sous-échantillons sectoriels ──────────────────────────────")
SECTORS = ['Agro-alimentaire & Boissons', 'Industrie (autres)',
           'Materiaux de construction',   'Energie & Mines']

for sec in SECTORS:
    df_s = df[df['sector'] == sec].copy()
    n    = df_s['firm_id'].nunique()
    if n < 3:
        print(f"  {sec:<38} → trop peu d'entreprises (n={n})")
        continue
    res_s = run_fe(df_s, 'zscore',
                   ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon'] + CONTROLS)
    if res_s:
        cs = res_s.params.get('spei12_mean', np.nan)
        ps = res_s.pvalues.get('spei12_mean', np.nan)
        cc = res_s.params.get('carbon_burden_mid', np.nan)
        pc = res_s.pvalues.get('carbon_burden_mid', np.nan)
        print(f"  {sec:<38}  n={res_s.nobs:3d}  "
              f"β_SPEI={cs:+.3f}(p={ps:.2f})  "
              f"β_CO2={cc:+.3f}(p={pc:.2f})")
    else:
        print(f"  {sec:<38} → modèle non convergent")

# ── Tableau synthèse ──────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("TABLEAU SYNTHÈSE ROBUSTESSE")
print("=" * 65)

CARBON_COLS = {
    'Main model ($50/tCO₂)': 'carbon_burden_mid',
    '$25/tCO₂ (low)':  'carbon_burden_low',
    '$75/tCO₂ (high)': 'carbon_burden_high',
    'SPEI minimum':     'carbon_burden_mid',
    'Drought months':   'carbon_burden_mid',
}

rows = []
for name, res in all_results.items():
    if res is None:
        continue
    ccol = CARBON_COLS.get(name, 'carbon_burden_mid')
    spei_col = 'spei12_min' if name == 'SPEI minimum' else 'spei12_mean'

    def fmt(v, p):
        s = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''
        return f"{v:+.3f}{s}" if not np.isnan(v) else '—'

    row = {'Spécification': name, 'N': res.nobs}
    row['β_SPEI']   = fmt(res.params.get(spei_col, np.nan),
                          res.pvalues.get(spei_col, 1))
    row['β_CO2']    = fmt(res.params.get(ccol, np.nan),
                          res.pvalues.get(ccol, 1))
    row['β_Inter.'] = '—'
    for inter in ['spei_x_carbon', 'spei_x_c', 'drought_x_c']:
        if inter in res.params.index:
            row['β_Inter.'] = fmt(res.params[inter], res.pvalues[inter])
            break
    rows.append(row)

rob_df = pd.DataFrame(rows).set_index('Spécification')
print(rob_df.to_string())

rob_df.to_excel('outputs/tables/table3_robustness.xlsx')
rob_df.to_csv('outputs/tables/table3_robustness.csv')

# ── Figure ────────────────────────────────────────────────────────────────────
specs, coefs, ci_lo, ci_hi, pvs = [], [], [], [], []
for name, res in all_results.items():
    if res is None:
        continue
    ccol = CARBON_COLS.get(name, 'carbon_burden_mid')
    if ccol in res.params.index:
        specs.append(name)
        coefs.append(res.params[ccol])
        ci_lo.append(res.conf_int().loc[ccol, 'lower'])
        ci_hi.append(res.conf_int().loc[ccol, 'upper'])
        pvs.append(res.pvalues[ccol])

colors = ['#E74C3C' if p < 0.01 else '#F39C12' if p < 0.05
          else '#3498DB' if p < 0.1 else '#95A5A6' for p in pvs]

fig, ax = plt.subplots(figsize=(10, 5))
y = range(len(specs))
ax.barh(y, coefs, color=colors, alpha=0.8, height=0.5, zorder=3)
ax.errorbar(coefs, y,
            xerr=[np.array(coefs) - np.array(ci_lo),
                  np.array(ci_hi) - np.array(coefs)],
            fmt='none', color='#2C3E50', capsize=4, linewidth=1.5, zorder=4)
ax.axvline(0, color='black', linewidth=1)
ax.set_yticks(list(y));  ax.set_yticklabels(specs, fontsize=9)
ax.set_xlabel('Coefficient beta — carbon burden', fontsize=11)
ax.set_title('Robustness: effect of transition risk (CO2)\n'
             '* p<0.10  ** p<0.05  *** p<0.01', fontsize=11)
ax.grid(True, alpha=0.3, axis='x')
ax.legend(handles=[
    Patch(color='#E74C3C', label='p < 0.01 (***)'),
    Patch(color='#F39C12', label='p < 0.05 (**)'),
    Patch(color='#95A5A6', label='Not significant'),
], fontsize=9)
plt.tight_layout()
plt.savefig('outputs/figures/fig_robustness.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n✅  outputs/tables/table3_robustness.xlsx")
print("✅  outputs/figures/fig_robustness.png")
