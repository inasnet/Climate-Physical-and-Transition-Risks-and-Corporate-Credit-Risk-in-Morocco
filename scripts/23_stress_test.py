"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 6 — Étape 6.5 : STRESS-TEST CLIMATIQUE                    ║
║  7 scenarios → combien d'entreprises basculent en distress ?      ║
║  Panel : 41 entreprises CSE | 2019-2024                           ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/table5_stress_test.xlsx
  outputs/figures/fig_stress_test.png
  outputs/figures/fig_stress_basculement.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, os
warnings.filterwarnings('ignore')

os.makedirs('outputs/tables',  exist_ok=True)
os.makedirs('outputs/figures', exist_ok=True)

df  = pd.read_csv('data/panel_final_merged.csv')
res = pd.read_csv('data/processed/fe_results_main.csv')

params    = dict(zip(res['variable'], res['coef']))
b_spei    = params.get('spei12_mean',       0)
b_carb    = params.get('carbon_burden_mid', 0)
b_inter   = params.get('spei_x_carbon',     0)

def classify(z):
    if z >= 2.99:  return 'Safe'
    if z >= 1.81:  return 'Grey'
    return 'Distress'

spei_base = df['spei12_mean'].mean()
scenarios = {
    'Baseline (observed)': {'spei': spei_base,           'carb': 'carbon_burden_mid'},
    'Tax 25$/tCO₂':       {'spei': spei_base,           'carb': 'carbon_burden_low'},
    'Tax 75$/tCO₂':       {'spei': spei_base,           'carb': 'carbon_burden_high'},
    'Mild drought':        {'spei': spei_base - 0.5,    'carb': 'carbon_burden_mid'},
    'Moderate drought':    {'spei': spei_base - 1.0,    'carb': 'carbon_burden_mid'},
    'Severe drought':      {'spei': spei_base - 1.5,    'carb': 'carbon_burden_mid'},
    'Worst case':          {'spei': spei_base - 1.5,    'carb': 'carbon_burden_high'},
}

# Base : dernière year disponible
yr_max  = df['year'].max()
df_base = df[df['year'] == yr_max].copy()
n_firms = len(df_base)

print("=" * 65)
print("PHASE 6 — STRESS-TEST CLIMATIQUE")
print("=" * 65)
print(f"  Base : {n_firms} entreprises (year {yr_max})")
print(f"  Average Z-score baseline : {df_base['zscore'].mean():.3f}")
print(f"  SPEI moyen baseline    : {spei_base:.3f}")

rows       = []
zone_data  = {}

for name, sc in scenarios.items():
    d   = df_base.copy()
    spei_choc = sc['spei']
    ccol      = sc['carb']

    d_spei  = b_spei  * (spei_choc - d['spei12_mean'])
    d_carb  = b_carb  * (d[ccol]   - d['carbon_burden_mid'])
    d_inter = b_inter * (spei_choc * d[ccol] - d['spei_x_carbon'])

    d['zscore_stress'] = d['zscore'] + d_spei + d_carb + d_inter
    d['zone_base']     = d['zscore'].apply(classify)
    d['zone_stress']   = d['zscore_stress'].apply(classify)

    n_dist_b  = (d['zone_base']   == 'Distress').sum()
    n_dist_s  = (d['zone_stress'] == 'Distress').sum()
    n_new     = ((d['zone_base'] != 'Distress') & (d['zone_stress'] == 'Distress')).sum()

    dz        = (d['zscore_stress'] - d['zscore']).mean()

    zone_data[name] = {
        'safe'    : (d['zone_stress'] == 'Safe').sum(),
        'grey'    : (d['zone_stress'] == 'Grey').sum(),
        'distress': n_dist_s,
    }
    rows.append({
        'Scenario'              : name,
        'SPEI choc'             : round(spei_choc, 3),
        'ΔAverage Z-score'        : round(dz, 3),
        'N distress (base)'     : n_dist_b,
        'N distress (stress)'   : n_dist_s,
        'N nouveaux en distress': n_new,
        '% en distress'         : f"{n_dist_s / n_firms * 100:.1f}%",
    })

stress_df = pd.DataFrame(rows).set_index('Scenario')
print("\n── Résultats ────────────────────────────────────────────────────")
print(stress_df.to_string())

# ─── Figure 1 : zones par scenario ───────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(f'Climate stress test — Impact on Altman zones\n'
             f'Casablanca Stock Exchange {yr_max} ({n_firms} firms)',
             fontsize=13, fontweight='bold')

scen_names = list(zone_data.keys())
safe_v  = [zone_data[s]['safe']     for s in scen_names]
grey_v  = [zone_data[s]['grey']    for s in scen_names]
dist_v  = [zone_data[s]['distress'] for s in scen_names]
x       = np.arange(len(scen_names))
w       = 0.6

ax1.bar(x, safe_v,  w, label='Safe zone (Z≥2.99)',     color='#27AE60', alpha=0.85)
ax1.bar(x, grey_v,  w, bottom=safe_v,                   label='Grey zone (1.81–2.99)', color='#F39C12', alpha=0.85)
ax1.bar(x, dist_v,  w, bottom=np.array(safe_v) + np.array(grey_v),
        label='Distress zone (Z<1.81)', color='#E74C3C', alpha=0.85)
ax1.set_xticks(x)
ax1.set_xticklabels([s.replace(' ', '\n') for s in scen_names], fontsize=8)
ax1.set_ylabel("Number of firms", fontsize=11)
ax1.set_title("A. Distribution of Altman zones", fontsize=11)
ax1.legend(fontsize=9);  ax1.grid(True, alpha=0.2, axis='y')
for xi, dv in zip(x, dist_v):
    ax1.text(xi, n_firms + 0.3, str(dv), ha='center', fontsize=9,
             color='#C0392B', fontweight='bold')

# Panneau B — ΔZ-score
delta_vals = [float(stress_df.loc[s, 'ΔAverage Z-score']) for s in scen_names]
colors_d   = ['#27AE60' if v >= 0 else '#E74C3C' for v in delta_vals]
bars2 = ax2.bar(x, delta_vals, w, color=colors_d, alpha=0.85, edgecolor='white')
ax2.axhline(0, color='black', lw=1.2)
ax2.set_xticks(x)
ax2.set_xticklabels([s.replace(' ', '\n') for s in scen_names], fontsize=8)
ax2.set_ylabel('Average Z-score change', fontsize=11)
ax2.set_title('B. Average impact on Z-score', fontsize=11)
ax2.grid(True, alpha=0.2, axis='y')
for bar, val in zip(bars2, delta_vals):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             val + (0.02 if val >= 0 else -0.08),
             f"{val:+.3f}", ha='center', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/figures/fig_stress_test.png', dpi=150, bbox_inches='tight')
plt.close()

# ─── Figure 2 : scatter basculement (worst scenario) ──────────────────────────
sc_worst  = scenarios['Worst case']
d_w       = df_base.copy()
d_w['dz'] = (b_spei  * (sc_worst['spei'] - d_w['spei12_mean']) +
             b_carb  * (d_w[sc_worst['carb']] - d_w['carbon_burden_mid']) +
             b_inter * (sc_worst['spei'] * d_w[sc_worst['carb']] - d_w['spei_x_carbon']))
d_w['zscore_stress'] = d_w['zscore'] + d_w['dz']
d_w['zone_base']     = d_w['zscore'].apply(classify)
d_w['zone_stress']   = d_w['zscore_stress'].apply(classify)
d_w['transition']    = d_w['zone_base'] + '→' + d_w['zone_stress']

color_map = {'Safe→Safe':'#27AE60','Grey→Distress':'#E67E22',
             'Safe→Distress':'#C0392B','Grey→Grey':'#F39C12',
             'Distress→Distress':'#922B21','Safe→Grey':'#F1C40F'}
sc_colors = [color_map.get(t, '#95A5A6') for t in d_w['transition']]

fig2, ax3 = plt.subplots(figsize=(11, 7))
ax3.scatter(d_w['zscore'], d_w['zscore_stress'],
            c=sc_colors, s=80, alpha=0.8, zorder=3)
z_min = min(d_w['zscore'].min(), d_w['zscore_stress'].min()) - 0.5
z_max = max(d_w['zscore'].max(), d_w['zscore_stress'].max()) + 0.5
ax3.plot([z_min, z_max], [z_min, z_max], 'k--', alpha=0.4, lw=1)
ax3.axhline(2.99, color='#27AE60', ls=':', alpha=0.7)
ax3.axhline(1.81, color='#E74C3C', ls=':', alpha=0.7)
ax3.axvline(2.99, color='#27AE60', ls=':', alpha=0.7)
ax3.axvline(1.81, color='#E74C3C', ls=':', alpha=0.7)

bascule = d_w[(d_w['zone_base'] != 'Distress') & (d_w['zone_stress'] == 'Distress')]
for _, row in bascule.iterrows():
    ax3.annotate(row.get('ticker', row.get('firm_id', '')),
                 xy=(row['zscore'], row['zscore_stress']),
                 xytext=(5, 5), textcoords='offset points', fontsize=7, color='#C0392B',
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=0.8))

from matplotlib.lines import Line2D
legend_el = [Line2D([0],[0], marker='o', color='w',
                    markerfacecolor=c, markersize=9, label=l)
             for l, c in [('Safe→Safe','#27AE60'),('Safe→Grey','#F1C40F'),
                           ('Safe→Distress','#C0392B'),('Grey→Distress','#E67E22'),
                           ('Distress→Distress','#922B21')]]
ax3.legend(handles=legend_el, fontsize=8, loc='upper left')
ax3.set_xlabel('Altman Z-score (observed)', fontsize=11)
ax3.set_ylabel('Altman Z-score (stress — worst scenario)', fontsize=11)
ax3.set_title('Worst case: SPEI−1.5 + $75/tCO₂\n'
              'Points below the diagonal = Z-score deterioration', fontsize=11)
ax3.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig('outputs/figures/fig_stress_basculement.png', dpi=150, bbox_inches='tight')
plt.close()

stress_df.to_excel('outputs/tables/table5_stress_test.xlsx')

print("\n✅  outputs/tables/table5_stress_test.xlsx")
print("✅  outputs/figures/fig_stress_test.png")
print("✅  outputs/figures/fig_stress_basculement.png")
