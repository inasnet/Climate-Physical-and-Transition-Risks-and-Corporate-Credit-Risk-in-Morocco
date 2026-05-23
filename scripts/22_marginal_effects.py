"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 6 — Étape 6.4 : EFFETS MARGINAUX DE L'INTERACTION H3      ║
║  ∂Z/∂SPEI = β₁ + β₃ × Carbon_Burden                             ║
║  Calculés aux 3 scenarios de taxe carbone                         ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/table4_marginal_effects.xlsx
  outputs/figures/fig_marginal_effects.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, os
warnings.filterwarnings('ignore')
from scipy import stats

os.makedirs('outputs/tables',  exist_ok=True)
os.makedirs('outputs/figures', exist_ok=True)

df_raw = pd.read_csv('data/panel_final_merged.csv')
res_df = pd.read_csv('data/processed/fe_results_main.csv')

params = dict(zip(res_df['variable'], res_df['coef']))
se_map = dict(zip(res_df['variable'], res_df['se']))

b1    = params.get('spei12_mean',    0)   # β_SPEI
b3    = params.get('spei_x_carbon',  0)   # β_interaction
b2    = params.get('carbon_burden_mid', 0) # β_carbone
se_b1 = se_map.get('spei12_mean',   0)
se_b3 = se_map.get('spei_x_carbon', 0)

print("=" * 65)
print("EFFETS MARGINAUX  ∂Z/∂SPEI = β₁ + β₃ × Carbon_Burden")
print("=" * 65)
print(f"  β₁ (SPEI)         = {b1:+.4f}")
print(f"  β₂ (CO2)          = {b2:+.4f}")
print(f"  β₃ (interaction)  = {b3:+.4f}")

# ─── Aux 3 scenarios ──────────────────────────────────────────────────────────
print("\n── Effects marginaux aux 3 scenarios ────────────────────────────")
scen_means = {
    '25$/tCO₂ (low)' : df_raw['carbon_burden_low'].mean(),
    '50$/tCO₂ (mid)' : df_raw['carbon_burden_mid'].mean(),
    '75$/tCO₂ (high)': df_raw['carbon_burden_high'].mean(),
}

rows = []
for scen, carb_val in scen_means.items():
    me    = b1 + b3 * carb_val
    se_me = np.sqrt(se_b1**2 + (carb_val**2) * se_b3**2)
    t     = me / se_me if se_me > 0 else np.nan
    p     = 2 * (1 - stats.t.cdf(abs(t), df=len(df_raw) - 7)) if se_me > 0 else np.nan
    sig   = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else 'n.s.'
    print(f"  {scen:<22}  charge={carb_val:.4f}  "
          f"∂Z/∂SPEI={me:+.4f}  SE={se_me:.4f}  p={p:.4f}  {sig}")
    rows.append({'Scenario': scen, 'Charge moy.': round(carb_val, 4),
                 '∂Z/∂SPEI': round(me, 4), 'SE': round(se_me, 4),
                 'p-value': round(p, 4), 'Sig.': sig})

# ─── Figure double panneau ────────────────────────────────────────────────────
carbon_range = np.linspace(df_raw['carbon_burden_mid'].min(),
                            df_raw['carbon_burden_mid'].max(), 200)
me_vals  = b1 + b3 * carbon_range
se_vals  = np.sqrt(se_b1**2 + (carbon_range**2) * se_b3**2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Marginal effects — dZ-score / dSPEI\n'
             'by carbon burden level (double FE model)',
             fontsize=13, fontweight='bold')

# Panneau A — courbe continue
ax1.plot(carbon_range, me_vals, color='#1F4E79', lw=2.5,
         label='∂Z/∂SPEI')
ax1.fill_between(carbon_range,
                 me_vals - 1.645 * se_vals,
                 me_vals + 1.645 * se_vals,
                 alpha=0.20, color='#2E75B6', label='90% CI')
ax1.fill_between(carbon_range,
                 me_vals - 1.960 * se_vals,
                 me_vals + 1.960 * se_vals,
                 alpha=0.10, color='#5B9BD5', label='95% CI')
ax1.axhline(0, color='red', ls='--', lw=1.2, alpha=0.7)

for (scen, carb_val), col in zip(scen_means.items(),
                                  ['#2ECC71', '#F39C12', '#E74C3C']):
    me_pt = b1 + b3 * carb_val
    ax1.axvline(carb_val, color=col, ls=':', alpha=0.7)
    ax1.scatter([carb_val], [me_pt], color=col, s=80, zorder=5,
                label=f'{scen}: {me_pt:+.3f}')

ax1.set_xlabel('Carbon burden (% revenue) — median scenario', fontsize=11)
ax1.set_ylabel('∂Z-score / ∂SPEI', fontsize=11)
ax1.set_title('A. Marginal effect by carbon burden', fontsize=11)
ax1.legend(fontsize=8);  ax1.grid(True, alpha=0.3)

# Panneau B — barres aux 3 scenarios
scen_labels = list(scen_means.keys())
me_scen     = [b1 + b3 * v for v in scen_means.values()]
se_scen     = [np.sqrt(se_b1**2 + v**2 * se_b3**2) for v in scen_means.values()]

bar_colors = ['#2ECC71', '#F39C12', '#E74C3C']
bars = ax2.bar(scen_labels, me_scen, color=bar_colors, alpha=0.8,
               width=0.5, edgecolor='white')
ax2.errorbar(scen_labels, me_scen,
             yerr=[1.96 * s for s in se_scen],
             fmt='none', color='#2C3E50', capsize=6, linewidth=2)
ax2.axhline(0, color='black', lw=1.2, ls='--')
for bar, val in zip(bars, me_scen):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             val + (0.05 if val >= 0 else -0.12),
             f"{val:+.3f}", ha='center', fontsize=10, fontweight='bold')
ax2.set_ylabel('∂Z-score / ∂SPEI', fontsize=11)
ax2.set_title('B. Marginal effect under the 3 scenarios', fontsize=11)
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('outputs/figures/fig_marginal_effects.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── Sauvegarde ───────────────────────────────────────────────────────────────
me_df = pd.DataFrame(rows).set_index('Scenario')
me_df.to_excel('outputs/tables/table4_marginal_effects.xlsx')

print("\n✅  outputs/tables/table4_marginal_effects.xlsx")
print("✅  outputs/figures/fig_marginal_effects.png")
