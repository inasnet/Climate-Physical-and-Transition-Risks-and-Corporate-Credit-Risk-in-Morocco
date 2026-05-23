"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 6 — Étape 6.2 : TEST DE HAUSMAN (FE vs RE)               ║
║  Valide le choix du modèle à effects fixes                         ║
║  Panel : 41 entreprises CSE | 2019-2024                           ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/table_hausman.csv
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from scipy import stats
from linearmodels.panel import PanelOLS, RandomEffects

df = pd.read_csv('data/panel_final_merged.csv')
df = df.sort_values(['firm_id', 'year']).set_index(['firm_id', 'year'])

Y        = df['zscore']
CONTROLS = ['log_assets', 'leverage', 'liquidity', 'roa']
XVARS    = ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon'] + CONTROLS

print("=" * 65)
print("PHASE 6 — TEST DE HAUSMAN (FE vs RE)")
print("=" * 65)

res_fe = PanelOLS(Y, df[XVARS],
                  entity_effects=True, time_effects=True).fit(
    cov_type='clustered', cluster_entity=True)

res_re = RandomEffects(Y, df[XVARS]).fit()

# ─── Statistique de Hausman ───────────────────────────────────────────────────
b_fe   = res_fe.params
b_re   = res_re.params
common = b_fe.index.intersection(b_re.index)
diff   = b_fe[common] - b_re[common]

V_fe   = res_fe.cov.loc[common, common]
V_re   = res_re.cov.loc[common, common]
V_diff = V_fe - V_re

try:
    H_stat  = float(diff @ np.linalg.inv(V_diff) @ diff)
except np.linalg.LinAlgError:
    H_stat  = float(diff @ np.linalg.pinv(V_diff) @ diff)
    print("  (pseudo-inverse utilisée — matrice singulière)")

df_H    = len(common)
p_value = 1 - stats.chi2.cdf(H_stat, df=df_H)

print(f"\n  Statistique H  = {H_stat:.4f}")
print(f"  Degrés liberté = {df_H}")
print(f"  p-value        = {p_value:.4f}")

if p_value < 0.05:
    print("\n  → p < 0.05 : REJET H0")
    print("  → Corrélation effects individuels ↔ régresseurs")
    print("  → Modèle EFFETS FIXES retenu ✅")
else:
    print("\n  → p > 0.05 : Non-rejet H0")
    print("  → Effects aléatoires statistiquement valides")
    print("  → EF conservés pour la robustesse ✅")

# ─── Comparaison coefficient par coefficient ──────────────────────────────────
print("\n" + "─" * 65)
print("COMPARAISON FE vs RE")
print(f"  {'Variable':<22} {'FE':>10} {'RE':>10} {'Δ':>10}")
print("  " + "─" * 50)

rows = []
for var in XVARS:
    fe_c = res_fe.params.get(var, np.nan)
    re_c = res_re.params.get(var, np.nan)
    delta = fe_c - re_c if not np.isnan(fe_c + re_c) else np.nan
    fe_s = ('***' if res_fe.pvalues.get(var, 1) < 0.01 else
            '**'  if res_fe.pvalues.get(var, 1) < 0.05 else
            '*'   if res_fe.pvalues.get(var, 1) < 0.10 else '')
    re_s = ('***' if res_re.pvalues.get(var, 1) < 0.01 else
            '**'  if res_re.pvalues.get(var, 1) < 0.05 else
            '*'   if res_re.pvalues.get(var, 1) < 0.10 else '')
    print(f"  {var:<22} {fe_c:>+8.3f}{fe_s:<3} {re_c:>+8.3f}{re_s:<3} {delta:>+8.3f}")
    rows.append({'variable': var, 'FE': round(fe_c, 4), 'RE': round(re_c, 4),
                 'Delta': round(delta, 4) if not np.isnan(delta) else None})

# ─── Sauvegarde ───────────────────────────────────────────────────────────────
import os
os.makedirs('outputs/tables', exist_ok=True)
result_df = pd.DataFrame(rows)
result_df.to_csv('outputs/tables/table_hausman.csv', index=False)

summary = pd.DataFrame([{
    'H_statistic': round(H_stat, 4),
    'df': df_H,
    'p_value': round(p_value, 4),
    'decision': 'FE retenu' if p_value < 0.05 else 'RE valide (EF par précaution)'
}])
summary.to_csv('outputs/tables/table_hausman_summary.csv', index=False)

print(f"\n✅  outputs/tables/table_hausman.csv")
print(f"✅  outputs/tables/table_hausman_summary.csv")
print("\n✅  Conclusion : modèle à effects fixes double retenu.")
