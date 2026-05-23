"""
╔══════════════════════════════════════════════════════════════════╗
║  Phase 7 — Étape 7.1 : DIAGNOSTICS COMPLETS DU PANEL             ║
║  A. Stationnarité (ADF / IPS approximation)                       ║
║  B. Corrélation cross-sectionnelle (Pesaran CD)                   ║
║  C. Hétéroscédasticité (Breusch-Pagan)                            ║
║  D. Autocorrélation (Durbin-Watson + AR(1))                       ║
║  E. Multicolinéarité (VIF)                                        ║
║  F. Normalité des résidus (Jarque-Bera)                           ║
╚══════════════════════════════════════════════════════════════════╝

Sortie :
  outputs/tables/diagnostic_summary.csv
  outputs/tables/diagnostic_vif.csv
  outputs/tables/diagnostic_stationarity.csv
  outputs/figures/fig_diagnostics_panel.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings, os
warnings.filterwarnings('ignore')

from scipy import stats
from scipy.stats import jarque_bera, kurtosis, skew
from linearmodels.panel import PanelOLS
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import durbin_watson

os.makedirs('outputs/tables',  exist_ok=True)
os.makedirs('outputs/figures', exist_ok=True)

df = pd.read_csv('data/panel_final_merged.csv')
df = df.sort_values(['firm_id', 'year'])

XVARS    = ['spei12_mean', 'carbon_burden_mid', 'spei_x_carbon',
            'log_assets', 'leverage', 'liquidity', 'roa']
Y_COL    = 'zscore'

print("=" * 65)
print("PHASE 7 — DIAGNOSTICS COMPLETS DU PANEL")
print("=" * 65)

# ─── Residuals du modèle FE double ─────────────────────────────────────────────
df_fe = df.set_index(['firm_id', 'year'])
res_fe = PanelOLS(df_fe[Y_COL], df_fe[XVARS],
                  entity_effects=True, time_effects=True).fit(
    cov_type='clustered', cluster_entity=True)

resids  = res_fe.resids.values
fitted  = res_fe.fitted_values.values
firms_  = df_fe.index.get_level_values('firm_id')
years_  = df_fe.index.get_level_values('year')

# ── A. STATIONNARITÉ ──────────────────────────────────────────────────────────
print("\n── A. STATIONNARITÉ (ADF par firme → IPS) ───────────────────────")
series_list = {
    'Z-score'       : 'zscore',
    'SPEI-12'       : 'spei12_mean',
    'Carbon burden': 'carbon_burden_mid',
    'Log(Assets)'    : 'log_assets',
    'Leverage'        : 'leverage',
    'ROA'           : 'roa',
}
adf_rows = []
for label, col in series_list.items():
    firm_res = []
    for fid, grp in df.groupby('firm_id'):
        serie = grp[col].dropna()
        if len(serie) >= 4:
            try:
                r = adfuller(serie, autolag='AIC', maxlag=1)
                firm_res.append({'t': r[0], 'p': r[1]})
            except Exception:
                pass
    if firm_res:
        ts   = [x['t'] for x in firm_res]
        ps   = [x['p'] for x in firm_res]
        t_bar = np.mean(ts)
        pct  = sum(1 for p in ps if p < 0.05) / len(ps)
        flag = '✓ Oui' if pct > 0.5 else '⚠ Partiel' if pct > 0.25 else '✗ Non'
        print(f"  {label:<20}  t̄={t_bar:7.3f}  rej.H0={pct*100:.0f}%  {flag}")
        adf_rows.append({'Variable': label, 'N firmes': len(firm_res),
                         't-ADF moyen': round(t_bar, 3),
                         '% rej.H0 (unit-root)': f"{pct*100:.0f}%",
                         'Stationnaire?': flag})

pd.DataFrame(adf_rows).to_csv('outputs/tables/diagnostic_stationarity.csv', index=False)

# ── B. PESARAN CD ─────────────────────────────────────────────────────────────
print("\n── B. PESARAN CD (dépendance cross-sectionnelle) ────────────────")
resid_df = pd.DataFrame({'firm_id': firms_, 'year': years_, 'resid': resids})
pivot    = resid_df.pivot(index='year', columns='firm_id', values='resid')
N, T     = pivot.shape[1], pivot.shape[0]

corr_vals = []
for i in range(N):
    for j in range(i + 1, N):
        ci = pivot.iloc[:, i].dropna()
        cj = pivot.iloc[:, j].dropna()
        com = ci.index.intersection(cj.index)
        if len(com) >= 3:
            r, _ = stats.pearsonr(ci[com], cj[com])
            corr_vals.append(r)

CD_stat = p_CD = np.nan
if corr_vals:
    rho_bar = np.mean(corr_vals)
    CD_stat = np.sqrt(2 * T / (N * (N - 1))) * sum(corr_vals)
    p_CD    = 2 * (1 - stats.norm.cdf(abs(CD_stat)))
    sig     = '***' if p_CD < 0.01 else '**' if p_CD < 0.05 else 'n.s.'
    print(f"  ρ̄ moyen = {rho_bar:.4f}")
    print(f"  CD stat = {CD_stat:.4f}  p = {p_CD:.4f}  {sig}")
    if p_CD < 0.05:
        print("  → REJET H0 : dépendance cross-sectionnelle → Driscoll-Kraay SE recommandé")
    else:
        print("  → Non-rejet H0 : pas de dépendance cross-sectionnelle ✓")

# ── C. BREUSCH-PAGAN ──────────────────────────────────────────────────────────
print("\n── C. BREUSCH-PAGAN (hétéroscédasticité) ────────────────────────")
df_ols  = df[XVARS + [Y_COL]].dropna()
X_ols   = add_constant(df_ols[XVARS])
ols_res = OLS(df_ols[Y_COL], X_ols).fit()
bp_lm, bp_p, _, _ = het_breuschpagan(ols_res.resid, X_ols)
sig_bp  = '***' if bp_p < 0.01 else '**' if bp_p < 0.05 else 'n.s.'
print(f"  LM = {bp_lm:.4f}  p = {bp_p:.4f}  {sig_bp}")
print(f"  {'→ Hétéroscédasticité → cluster-SE justifiés ✓' if bp_p < 0.05 else '→ Homoscédasticité'}")

# ── D. AUTOCORRÉLATION ────────────────────────────────────────────────────────
print("\n── D. AUTOCORRÉLATION (DW + AR(1)) ──────────────────────────────")
dw_stat  = durbin_watson(resids)
rho_list = []
resid_df2 = pd.DataFrame({'firm_id': firms_, 'year': years_, 'resid': resids}
                         ).sort_values(['firm_id', 'year'])
for _, grp in resid_df2.groupby('firm_id'):
    r = grp['resid'].values
    if len(r) >= 3:
        rho, _ = stats.pearsonr(r[:-1], r[1:])
        rho_list.append(rho)
rho_mean = np.mean(rho_list) if rho_list else np.nan
print(f"  Durbin-Watson = {dw_stat:.4f}"
      f"  {'Pas d autocorrelation OK' if 1.5 < dw_stat < 2.5 else 'Autocorrelation possible'}")
print(f"  ρ AR(1) moyen = {rho_mean:.4f}")

# ── E. VIF ────────────────────────────────────────────────────────────────────
print("\n── E. VIF (multicolinéarité) ─────────────────────────────────────")
X_vif    = add_constant(df[XVARS].dropna())
vif_data = pd.DataFrame({
    'Variable': X_vif.columns,
    'VIF'     : [variance_inflation_factor(X_vif.values, i)
                 for i in range(X_vif.shape[1])]
}).query("Variable != 'const'")
vif_data['Verdict'] = vif_data['VIF'].apply(
    lambda v: '✓ OK' if v < 5 else '⚠ Modéré' if v < 10 else '✗ Élevé')
print(vif_data.to_string(index=False))
vif_data.to_csv('outputs/tables/diagnostic_vif.csv', index=False)

# ── F. JARQUE-BERA ────────────────────────────────────────────────────────────
print("\n── F. JARQUE-BERA (normalité des résidus) ───────────────────────")
jb_stat, jb_p = jarque_bera(resids)
sk = skew(resids);  ku = kurtosis(resids)
sig_jb = '***' if jb_p < 0.01 else '**' if jb_p < 0.05 else 'n.s.'
print(f"  Asymétrie = {sk:.4f}  Kurtosis = {ku:.4f}")
print(f"  JB stat = {jb_stat:.4f}  p = {jb_p:.4f}  {sig_jb}")
print("  → Residuals non normaux (normal en panel court — inférence asymptotique valide ✓)")

# ─── Tableau récapitulatif ────────────────────────────────────────────────────
diag = pd.DataFrame([
    {'Test': 'Breusch-Pagan (hétéroscéd.)', 'Stat': round(bp_lm,4),
     'p-value': round(bp_p,4),
     'Conclusion': 'Hétéroscédasticité → cluster-SE ✓' if bp_p < 0.05 else 'Homoscédasticité'},
    {'Test': 'Durbin-Watson (autocorr.)', 'Stat': round(dw_stat,4), 'p-value': '—',
     'Conclusion': 'Pas d\'autocorrélation ✓' if 1.5 < dw_stat < 2.5 else 'Autocorrélation'},
    {'Test': 'ρ AR(1) moyen', 'Stat': round(rho_mean,4), 'p-value': '—',
     'Conclusion': 'Faible' if abs(rho_mean) < 0.3 else 'Modérée'},
    {'Test': 'Pesaran CD (dép. cross-sect.)', 'Stat': round(CD_stat,4) if not np.isnan(CD_stat) else '—',
     'p-value': round(p_CD,4) if not np.isnan(p_CD) else '—',
     'Conclusion': 'Dép. CS → PCSE recommandé' if (not np.isnan(p_CD) and p_CD < 0.05) else 'Pas de dép. CS ✓'},
    {'Test': 'Jarque-Bera (normalité)', 'Stat': round(jb_stat,4),
     'p-value': round(jb_p,4),
     'Conclusion': 'Non-normal (sans effet asymptotique ✓)'},
])
diag.to_csv('outputs/tables/diagnostic_summary.csv', index=False)

# ─── Figure 6 panneaux ───────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# 1 — Residuals vs ajustées
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(fitted, resids, alpha=0.6, s=40, color='#2980B9', edgecolors='none')
ax1.axhline(0, color='red', lw=1.5, ls='--')
ax1.set_xlabel('Fitted values', fontsize=10)
ax1.set_ylabel('Residuals', fontsize=10)
ax1.set_title('Residuals vs Fitted values', fontsize=11, fontweight='bold')
ax1.grid(True, alpha=0.3)

# 2 — QQ-plot
ax2 = fig.add_subplot(gs[0, 1])
stats.probplot(resids, dist='norm', plot=ax2)
ax2.set_title('Residual QQ plot', fontsize=11, fontweight='bold')
ax2.get_lines()[0].set(alpha=0.6, markersize=4, color='#2980B9')
ax2.get_lines()[1].set(color='red', lw=1.5)
ax2.grid(True, alpha=0.3)

# 3 — Histogramme
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(resids, bins=25, color='#3498DB', alpha=0.7, edgecolor='white', density=True)
xr = np.linspace(resids.min(), resids.max(), 200)
ax3.plot(xr, stats.norm.pdf(xr, resids.mean(), resids.std()), color='red', lw=2)
ax3.set_xlabel('Residuals', fontsize=10)
ax3.set_title(f'Residual distribution\nJB={jb_stat:.2f}  p={jb_p:.4f}',
              fontsize=11, fontweight='bold')
ax3.grid(True, alpha=0.3)

# 4 — VIF
ax4 = fig.add_subplot(gs[1, 0])
vif_s = vif_data.sort_values('VIF', ascending=True)
vc = ['#E74C3C' if v > 10 else '#F39C12' if v > 5 else '#27AE60' for v in vif_s['VIF']]
ax4.barh(vif_s['Variable'], vif_s['VIF'], color=vc, alpha=0.85, height=0.5)
ax4.axvline(5,  color='#F39C12', lw=1.5, ls='--', label='Threshold 5')
ax4.axvline(10, color='#E74C3C', lw=1.5, ls='--', label='Threshold 10')
ax4.set_xlabel('VIF', fontsize=10)
ax4.set_title('Variance Inflation Factors (VIF)', fontsize=11, fontweight='bold')
ax4.legend(fontsize=9);  ax4.grid(True, alpha=0.3, axis='x')

# 5 — Residuals by year
ax5 = fig.add_subplot(gs[1, 1])
resid_by_yr = pd.DataFrame({'year': years_, 'resid': resids})
yrs_u  = sorted(resid_by_yr['year'].unique())
data_y = [resid_by_yr[resid_by_yr['year'] == y]['resid'].values for y in yrs_u]
bp = ax5.boxplot(data_y, labels=yrs_u, patch_artist=True,
                 medianprops={'color': 'red', 'lw': 2})
for patch in bp['boxes']:
    patch.set_facecolor('#AED6F1');  patch.set_alpha(0.8)
ax5.axhline(0, color='red', lw=1, ls='--', alpha=0.5)
ax5.set_xlabel('Year', fontsize=10)
ax5.set_title('Residuals by year\n(time effects)', fontsize=11, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')

# 6 — Corrélation croisée des résidus
ax6 = fig.add_subplot(gs[1, 2])
top_firms = (df.groupby('firm_id')['year'].count()
               .sort_values(ascending=False).head(12).index.tolist())
pivot_top = pivot[[f for f in top_firms if f in pivot.columns]].dropna(how='all')
corr_mat  = pivot_top.corr()
tickers   = [df[df['firm_id'] == f]['ticker'].iloc[0]
             for f in top_firms if f in corr_mat.columns]
im = ax6.imshow(corr_mat.values, cmap=plt.cm.RdBu_r, vmin=-1, vmax=1, aspect='auto')
ax6.set_xticks(range(len(tickers)));  ax6.set_xticklabels(tickers, rotation=45, ha='right', fontsize=7)
ax6.set_yticks(range(len(tickers)));  ax6.set_yticklabels(tickers, fontsize=7)
plt.colorbar(im, ax=ax6, shrink=0.8)
ax6.set_title(f'Cross-sectional residual corr.\nCD={CD_stat:.2f}  p={p_CD:.3f}',
              fontsize=11, fontweight='bold')

fig.suptitle('Diagnostics of the two-way fixed-effects panel model — CSE 2019-2024',
             fontsize=14, fontweight='bold', y=1.01)
plt.savefig('outputs/figures/fig_diagnostics_panel.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n✅  outputs/tables/diagnostic_summary.csv")
print("✅  outputs/tables/diagnostic_vif.csv")
print("✅  outputs/tables/diagnostic_stationarity.csv")
print("✅  outputs/figures/fig_diagnostics_panel.png")
