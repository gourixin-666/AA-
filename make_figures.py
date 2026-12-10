"""Publication figures for the h-BN mixed-mode paper. Every plotted number is read from the files exported by / written
during the LAMMPS-GUI runs (gui/: Charts-window CSV exports, dump files, renders); verify_gui.py checks them against
the result files. Fig. 7 needs gui/chart_paths.csv (LAMMPS minimisation paths) and is skipped while it is missing."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec, ticker
from matplotlib.image import imread
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import gui_data as GD

W = GD.W
OUT = os.path.join(W, 'figures'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.labelsize': 9.5,
    'axes.linewidth': 1.0, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 4, 'ytick.major.size': 4, 'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'legend.fontsize': 7.5, 'legend.frameon': True, 'legend.edgecolor': '0.3', 'legend.fancybox': False,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.dpi': 120, 'lines.linewidth': 1.6,
    'grid.color': '0.85', 'grid.linestyle': '--', 'grid.linewidth': 0.6})
CP, CM, C3, C4 = '#1f6f9f', '#b3501f', '#2e8b57', '#7b3294'      # +s (blue), -s (orange), extra series
MC = {'ILPC': '#1f6f9f', 'ILP': '#2e8b57', 'MBDC': '#7b3294', 'TSC': '#b3501f'}
MNAME = {'ILPC': 'ILP + Coulomb (HSE+MBD)', 'ILP': 'ILP without Coulomb', 'MBDC': 'ILP bulk MBD + Coulomb', 'TSC': 'ILP bulk TS + Coulomb'}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png')); plt.close(fig); print('saved', name)


OP = GD.chart('opening'); TH = GD.chart('thresholds'); BR = GD.chart('branches'); CU = GD.chart('curvature')
EN = GD.chart('envelope'); PE = GD.chart('pathe'); IM = GD.chart('imperf')
PA = GD.chart('paths') if os.path.exists(GD.G('chart_paths.csv')) else None
frac = lambda c: (c[0] / 100.0, c[1])                       # thresholds: x = tension (%) x 100
smax = {}
for k in MC:
    d = OP[f'sig_{k}'][0] / 1e4 + 2.90; s = OP[f'sig_{k}'][1]; smax[k] = (s.max(), d[np.argmax(s)])

# ================================================================ Fig. 1  model and stacking landscape
def grid(name, n=36, cells=5):
    d = GD.read_dump(GD.G(f'map_{name}.dump')); o = np.argsort(d['id'])
    x, y, q = d['x'][o][4 * n * n:5 * n * n], d['y'][o][4 * n * n:5 * n * n], d['q'][o][4 * n * n:5 * n * n]
    X0, Y0, Q = x.reshape(n, n), y.reshape(n, n), q.reshape(n, n)
    v1 = np.array([X0[1, 0] - X0[0, 0], Y0[1, 0] - Y0[0, 0]]); v2 = np.array([X0[0, 1] - X0[0, 0], Y0[0, 1] - Y0[0, 0]])
    N = cells * n + 1; ii, jj = np.meshgrid(np.arange(N) - (cells * n) // 2, np.arange(N) - (cells * n) // 2, indexing='ij')
    X = X0[0, 0] + ii * v1[0] + jj * v2[0]; Y = Y0[0, 0] + ii * v1[1] + jj * v2[1]
    return X, Y, Q[ii % n, jj % n], n * v1, n * v2


fig = plt.figure(figsize=(7.4, 6.4))
gs = gridspec.GridSpec(2, 2, height_ratios=[0.8, 1], hspace=0.3, wspace=0.42)
ax = fig.add_subplot(gs[0, 0]); img = imread(GD.G('structure_top.0.png'))
ax.imshow(img[30:1170, 340:1060]); ax.axis('off'); ax.set_title("(a) AA' bilayer, top view", loc='left')
ax = fig.add_subplot(gs[0, 1]); img = imread(GD.G('structure_side.0.png'))
ax.imshow(img[150:380, 80:1520]); ax.axis('off'); ax.set_title('(b) Side view', loc='left')
ax.text(0.02, -0.15, 'B (bottom) pink, N (bottom) blue,\nB (top) orange, N (top) cyan', transform=ax.transAxes, fontsize=7.5, va='top')
for k, (name, ttl, lab, cmap) in enumerate((('E_relaxed', '(c) Stacking energy, relaxed gap', 'ΔE (meV/atom)', 'viridis'),
                                             ('d_relaxed', '(d) Relaxed interlayer distance', 'd (Å)', 'magma'))):
    ax = fig.add_subplot(gs[1, k])
    X, Y, Q, A1, A2 = grid(name)
    pc = ax.pcolormesh(X, Y, Q, cmap=cmap, shading='gouraud', rasterized=True)
    if name == 'E_relaxed':
        ax.contour(X, Y, Q, levels=8, colors='w', linewidths=0.4, alpha=0.7)
    ax.set_aspect('equal'); ax.set_xlabel('Upper-layer shift u$_x$ (Å)'); ax.set_ylabel('u$_y$ (Å)'); ax.set_title(ttl, loc='left')
    e = (A1 + A2) / np.linalg.norm(A1 + A2); b = np.linalg.norm(A1) / math.sqrt(3)
    ax.annotate('', xy=b * e, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='w', lw=1.4))
    ax.annotate('', xy=-b * e, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color='w', lw=1.4, ls='--'))
    ax.text(*(1.15 * b * e + np.array([0.05, 0.05])), '+e', color='w', fontsize=8, fontweight='bold')
    ax.text(*(-1.35 * b * e + np.array([-0.15, -0.15])), '−e', color='w', fontsize=8, fontweight='bold')
    ax.plot(0, 0, 'o', ms=4, mfc='w', mec='k', mew=0.6); ax.text(0.08, -0.3, "AA'", color='w', fontsize=7.5)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.4, 2.4)
    cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03); cb.set_label(lab)
save(fig, 'Fig1_model')

# ================================================================ Fig. 2  opening response and shear path
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8)); plt.subplots_adjust(wspace=0.32, hspace=0.38)
ax = axs[0, 0]
for k in MC:
    d = OP[f'E_{k}'][0] / 1e4 + 2.90; ax.plot(d, OP[f'E_{k}'][1], color=MC[k], label=MNAME[k], lw=1.4)
ax.axhspan(-0.326 - 0.026, -0.326 + 0.026, color='0.85', zorder=0, label='Expt. cohesion, Ref. [34]')
ax.set_xlim(2.9, 8); ax.set_ylim(-0.55, 0.15); ax.set_xlabel('Interlayer distance d (Å)'); ax.set_ylabel('Energy (J m$^{-2}$)')
ax.set_title("(a) Opening at AA' stacking", loc='left'); ax.legend(fontsize=6.3, loc='lower right'); ax.grid(True, alpha=0.4)
ax = axs[0, 1]
for k in MC:
    d = OP[f'sig_{k}'][0] / 1e4 + 2.90; ax.plot(d, OP[f'sig_{k}'][1], color=MC[k], lw=1.4)
    ax.plot(smax[k][1], smax[k][0], 'o', color=MC[k], ms=4)
ax.axhline(0, color='0.5', lw=0.6); ax.set_xlim(2.9, 8); ax.set_ylim(-3, 3.6)
ax.set_xlabel('Interlayer distance d (Å)'); ax.set_ylabel('Normal traction σ (GPa)'); ax.set_title('(b) Traction–separation', loc='left')
ax.annotate(f'σ$_{{max}}$ = {smax["ILPC"][0]:.3f} GPa', xy=(smax['ILPC'][1], smax['ILPC'][0]), xytext=(4.6, 2.3), fontsize=7.5,
            arrowprops=dict(arrowstyle='-', lw=0.6)); ax.grid(True, alpha=0.4)
u = PE['E_rel'][0] / 1e4 - 1.45
ax = axs[1, 0]
ax.plot(u, PE['E_rel'][1], color=CP, label='relaxed gap (σ = 0)'); ax.plot(u, PE['E_cla'][1], '--', color='0.4', lw=1.1, label='clamped gap')
ax.axvline(0, color='0.6', lw=0.6); ax.set_xlabel('Shift u$_∥$ along e (Å)'); ax.set_ylabel('ΔE (meV/atom)')
ax.set_title('(c) Energy along e', loc='left'); ax.legend(fontsize=7, loc='upper left'); ax.grid(True, alpha=0.4)
ax.text(1.0, 0.6, 'N over N\nB over hollow', fontsize=6.8, ha='center'); ax.text(-1.05, 2.6, 'B over B\nN over hollow', fontsize=6.8, ha='center')
ax = axs[1, 1]
ax.plot(u, PE['tau_rel'][1], color=CP, label='relaxed gap'); ax.plot(u, PE['tau_cla'][1], '--', color='0.4', lw=1.1, label='clamped gap')
ip = np.argmax(np.where(u > 0, PE['tau_rel'][1], -9)); im = np.argmin(np.where(u < 0, PE['tau_rel'][1], 9))
ax.plot(u[ip], PE['tau_rel'][1][ip], 'o', color=CP, ms=4); ax.plot(u[im], PE['tau_rel'][1][im], 'o', color=CM, ms=4)
ax.annotate(f'{PE["tau_rel"][1][ip]:.3f} GPa', xy=(u[ip], PE['tau_rel'][1][ip]), xytext=(u[ip] + 0.15, PE['tau_rel'][1][ip] + 0.1), fontsize=7)
ax.annotate(f'−{-PE["tau_rel"][1][im]:.3f} GPa', xy=(u[im], PE['tau_rel'][1][im]), xytext=(u[im] + 0.12, PE['tau_rel'][1][im] - 0.12), fontsize=7)
ax.axhline(0, color='0.6', lw=0.6); ax.set_xlabel('Shift u$_∥$ along e (Å)'); ax.set_ylabel('Shear stress to hold the shift (GPa)')
ax.set_title('(d) Restoring shear stress', loc='left'); ax.legend(fontsize=7, loc='lower right'); ax.grid(True, alpha=0.4)
save(fig, 'Fig2_opening_path')

# ================================================================ Fig. 3  thresholds versus tension
fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.9), gridspec_kw=dict(wspace=0.38))
ax = axs[0]
for key, col, ls, lab in (('CTp', CP, '-o', '+s, constant tension'), ('CGp', CP, '--s', '+s, clamped gap'),
                          ('CTm', CM, '-o', '−s, constant tension'), ('CGm', CM, '--s', '−s, clamped gap')):
    x, y = frac(TH[f'tc_ILPC_{key}']); ax.plot(x, y, ls, color=col, ms=3, mfc=col if 'CT' in key else 'none', label=lab, lw=1.3)
ax.set_xlabel('Normal tension (% of σ$_{max}$)'); ax.set_ylabel('Critical shear τ$_c$ (GPa)'); ax.set_title('(a) First local instability', loc='left')
ax.set_ylim(0, 1.08); ax.legend(fontsize=6.3, loc='lower left'); ax.grid(True, alpha=0.4)
ax = axs[1]
for key, col, lab in (('CTp', CP, '+s'), ('CTm', CM, '−s')):
    x, y = frac(TH[f'open_{key}']); ax.plot(x, y, '-o', color=col, ms=3, label=f'{lab}: opening share')
    x, y = frac(TH[f'trans_{key}']); ax.plot(x, y, ':^', color=col, ms=3, lw=1.1, label=f'{lab}: transverse share')
ax.set_xlabel('Normal tension (% of σ$_{max}$)'); ax.set_ylabel('Share of the soft mode (%)'); ax.set_title('(b) Soft-mode composition', loc='left')
ax.set_ylim(-3, 105); ax.legend(fontsize=6, loc='center left'); ax.grid(True, alpha=0.4)
ax = axs[2]
for s, col in (('p', CP), ('m', CM)):
    x, yc = frac(TH[f'tc_ILPC_CG{s}']); _, yt = frac(TH[f'tc_ILPC_CT{s}'])
    ax.plot(x, yc / yt, '-o', color=col, ms=3, label=f'{"+" if s == "p" else "−"}s')
ax.axhline(1, color='0.5', lw=0.6); ax.set_yscale('log'); ax.set_yticks([1, 1.5, 2, 3, 4]); ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
ax.yaxis.set_minor_formatter(ticker.NullFormatter())
ax.set_xlabel('Normal tension (% of σ$_{max}$)'); ax.set_ylabel('τ$_c$(clamped) / τ$_c$(constant)'); ax.set_title('(c) Effect of gap restraint', loc='left')
ax.legend(fontsize=7, loc='upper left'); ax.grid(True, which='both', alpha=0.4)
save(fig, 'Fig3_thresholds')

# ================================================================ Fig. 4  competing branches and curvatures
J = json.load(open(os.path.join(W, 'out', 'branches.json')))
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
xf, yf = BR['tauF_CTp']; xt, yt = BR['tauT_CTp']
ax.plot(xf / 400, yf, '-', color=C4, label='τ$_F$: fold of (u$_∥$, d) block, +s')
ax.plot(xt / 400, yt, '-', color=CP, label='τ$_T$: transverse curvature = 0, +s')
xm, ym = BR['tauF_CTm']; ax.plot(xm / 400, ym, '-', color=CM, label='τ$_F$, −s')
xo = None
g = [(a / 400, b - dict(zip(xf, yf))[a]) for a, b in zip(xt, yt)]
(f0, g0), (f1, g1) = g[-2], g[-1]; xo = f1 + (f1 - f0) * (-g1) / (g1 - g0)
ax.axvline(xo, color='0.4', ls=':', lw=1.0); ax.text(xo - 1.5, 0.95, f'crossover\n{xo:.1f}%', ha='right', fontsize=7)
ax.set_xlabel('Normal tension (% of σ$_{max}$)'); ax.set_ylabel('Shear on the mirror path (GPa)'); ax.set_title('(a) Competing instabilities', loc='left')
ax.legend(fontsize=6.3, loc='lower left'); ax.grid(True, alpha=0.4); ax.set_ylim(0, 1.1)
ins = inset_axes(ax, width='38%', height='38%', loc='upper right', borderpad=1.0)
for (xx, yy, col) in ((xf, yf, C4), (xt, yt, CP)):
    k = (xx / 400 >= 82) & (xx / 400 <= 92); ins.plot(xx[k] / 400, yy[k], '-o', color=col, ms=2)
ins.axvline(xo, color='0.4', ls=':', lw=0.8); ins.tick_params(labelsize=6); ins.minorticks_off()
ax = axs[1]
cols = {'0': '#08306b', '50': '#2171b5', '85': '#6baed6', '87p25': '#984ea3', '90': '#e6550d', '95': '#a63603'}
for key, col in cols.items():
    x, y = CU[f'kT_{key}']; ax.plot(x / 1e4, y, '-', color=col, lw=1.2, label=f'{key.replace("p", ".")}%')
    x, y = CU[f'kS_{key}']; ax.plot(x / 1e4, y, '--', color=col, lw=1.0)
ax.axhline(0, color='0.4', lw=0.7)
ax.set_xlabel('Shear τ along +e (GPa)'); ax.set_ylabel('Curvature (eV Å$^{-2}$ per cell)'); ax.set_title('(b) Curvatures on the mirror path', loc='left')
ax.legend(fontsize=6.2, ncol=2, loc='upper right', title='solid: transverse, dashed: (u$_∥$, d)', title_fontsize=6)
ax.set_ylim(-0.02, 0.22); ax.grid(True, alpha=0.4)
save(fig, 'Fig4_branches')

# ================================================================ Fig. 5  shear direction and imperfection sensitivity
fig = plt.figure(figsize=(7.6, 3.1)); gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1, 1], wspace=0.42)
ax = fig.add_subplot(gs[0], projection='polar')
for f, col in ((0, '#08306b'), (50, '#2171b5'), (90, '#e6550d')):
    x, y = EN[f'tc_phi_{f}']; phi = x / 100 * 3.75
    base = {round(p, 4): t for p, t in zip(phi, y) if p <= 60.0001}
    P = sorted(base); full_p, full_t = [], []
    for kk in range(6):                                 # D3h: mirror lines every 60 deg
        seg = P if kk % 2 == 0 else [60 - p for p in reversed(P)]
        full_p += [60 * kk + p for p in seg]; full_t += [base[round(p, 4)] for p in (P if kk % 2 == 0 else list(reversed(P)))]
    ax.plot(np.radians(full_p + [360]), full_t + [full_t[0]], color=col, lw=1.3, label=f'{f}%')
    chk = [(p, t) for p, t in zip(phi, y) if p > 60.0001]
    ax.plot(np.radians([p for p, _ in chk]), [t for _, t in chk], 'o', color=col, ms=3, mfc='none')
ax.set_title('(a) τ$_c$(φ) (GPa)', loc='left', pad=14); ax.set_rlabel_position(100); ax.tick_params(labelsize=6.5)
ax.legend(fontsize=6.3, loc='upper left', bbox_to_anchor=(-0.32, 1.12), ncol=1, title='tension', title_fontsize=6)
ax = fig.add_subplot(gs[1])
for f, col in ((0, '#08306b'), (50, '#2171b5'), (90, '#e6550d')):
    x, y = EN[f'tc_phi_{f}']; phi = x / 100 * 3.75; k = phi <= 60.0001
    ax.plot(phi[k], y[k], '-o', color=col, ms=2.5, label=f'{f}%')
    x2, y2 = EN[f'perp_phi_{f}']
ax.set_xlabel('Shear direction φ from e (deg)'); ax.set_ylabel('τ$_c$ (GPa)'); ax.set_title('(b) Irreducible sector', loc='left')
ax.set_xticks([0, 15, 30, 45, 60]); ax.text(1, 0.05, '+e', fontsize=7); ax.text(52, 0.05, '≡ −e', fontsize=7)
ax.legend(fontsize=6.5, title='tension', title_fontsize=6.5); ax.grid(True, alpha=0.4); ax.set_ylim(0, 0.95)
ax = fig.add_subplot(gs[2])
for f, col in ((0, '#08306b'), (50, '#2171b5')):
    x, y = IM[f'drop_{f}']; phi = x / 800; ax.loglog(phi, y, 'o', color=col, ms=4, label=f'{f}%')
    k = phi <= 1.0001; sl = np.polyfit(np.log(phi[k]), np.log(y[k]), 1)
    pp = np.array([0.1, 4]); ax.loglog(pp, np.exp(sl[1]) * pp ** sl[0], '-', color=col, lw=0.9)
    ax.text(0.5 if f == 0 else 1.2, np.exp(sl[1]) * (0.5 if f == 0 else 1.2) ** sl[0] * (1.7 if f == 0 else 0.55), f'slope {sl[0]:.3f}', color=col, fontsize=7)
ax.set_xlabel('Misalignment φ (deg)'); ax.set_ylabel('τ$_c$(0) − τ$_c$(φ) (GPa)'); ax.set_title('(c) Imperfection sensitivity', loc='left')
ax.legend(fontsize=6.5, loc='lower right'); ax.grid(True, which='both', alpha=0.3)
save(fig, 'Fig5_direction')

# ================================================================ Fig. 6  interlayer-model dependence
fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.9), gridspec_kw=dict(wspace=0.4))
for ax, s, ttl in ((axs[0], 'p', '(a) +s, constant tension'), (axs[1], 'm', '(b) −s, constant tension')):
    for k in MC:
        x, y = frac(TH[f'tc_{k}_CT{s}']); ax.plot(x, y, '-o', color=MC[k], ms=2.6, lw=1.2, label=MNAME[k])
    ax.set_xlabel('Tension (% of model σ$_{max}$)'); ax.set_ylabel('τ$_c$ (GPa)'); ax.set_title(ttl, loc='left'); ax.grid(True, alpha=0.4)
    ax.set_ylim(0, 1.0 if s == 'p' else 0.45)
axs[0].legend(fontsize=5.6, loc='lower left')
ax = axs[2]
names = list(MC); xx = np.arange(len(names))
Eb = [-OP[f'E_{k}'][1].min() for k in names]
ax.bar(xx - 0.2, Eb, 0.38, color=[MC[k] for k in names], ec='k', lw=0.4, label='work of separation (J m$^{-2}$)')
ax2 = ax.twinx(); ax2.plot(xx + 0.2, [smax[k][0] for k in names], 'D', color='k', ms=5, label='σ$_{max}$ (GPa)')
ax.set_xticks(xx); ax.set_xticklabels(['ILP+C', 'ILP', 'MBD+C', 'TS+C'], fontsize=7); ax.minorticks_off(); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Work of separation (J m$^{-2}$)'); ax2.set_ylabel('Opening limit σ$_{max}$ (GPa)'); ax2.minorticks_off()
ax.axhspan(0.300, 0.352, color='0.88', zorder=0); ax.set_ylim(0, 0.6); ax2.set_ylim(0, 3.6)
ax.set_title('(c) Opening properties', loc='left')
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=6, loc='upper left')
save(fig, 'Fig6_models')

# ================================================================ Fig. 7  independent LAMMPS minimisation, rigid vs flexible layers
if PA is not None:
    P = json.load(open(os.path.join(W, 'out', 'paths.json')))
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.9), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1, 1.15]))
    for ax, f, ttl in ((axs[0], 0, '(a) σ = 0'), (axs[1], 90, '(b) σ = 0.9 σ$_{max}$')):
        for s, col in (('p', CP), ('m', CM)):
            for mdl, ls, mk in (('R', '-', None), ('F', '--', 'o')):
                key = f'u_{mdl}_CT_{s}_{f}'
                if key in PA:
                    rec = next(r for r in P if r['frac'] == f and r['protocol'] == 'constant' and r['sense'] == (1 if s == 'p' else -1)
                               and r['model'] == ('rigid' if mdl == 'R' else 'flexible'))
                    x, y = PA[key]; k = x / 2e4 <= rec['last_stable'] + 1e-9      # stable part only (last row = after the jump)
                    x, y = x[k], y[k]
                    ax.plot(x / 2e4, y, ls, color=col, lw=1.2, marker=mk, ms=2, mfc='none',
                                            label=f'{"+" if s == "p" else "−"}s, {"rigid" if mdl == "R" else "flexible"}')
            tc = next(r['tau_hessian'] for r in P if r['frac'] == f and r['protocol'] == 'constant' and r['sense'] == (1 if s == 'p' else -1))
            ax.axvline(tc, color=col, ls=':', lw=1.0)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_xlabel('Applied shear τ (GPa)'); ax.set_ylabel('Relative shift u$_∥$ (Å)'); ax.set_title(ttl, loc='left'); ax.grid(True, alpha=0.4)
    axs[0].legend(fontsize=5.8, loc='lower left'); axs[1].text(0.03, 0.97, 'dotted: Hessian τ$_c$', transform=axs[1].transAxes, ha='left', va='top', fontsize=6.5)
    ax = axs[2]
    rows = sorted([r for r in P if r['first_jump'] is not None], key=lambda r: (r['protocol'] != 'constant', -r['sense'], r['frac']))
    lab = [f"{r['frac']}% {'CT' if r['protocol'] == 'constant' else 'CG'}{'+' if r['sense'] > 0 else '−'}" for r in rows if r['model'] == 'rigid']
    rig = [r for r in rows if r['model'] == 'rigid']; flx = {(r['frac'], r['protocol'], r['sense']): r for r in rows if r['model'] == 'flexible'}
    xx = np.arange(len(rig))
    ax.plot(xx, [r['tau_hessian'] for r in rig], '_', color='k', ms=14, mew=2, label='Hessian (rigid)')
    ax.errorbar(xx - 0.15, [0.5 * (r['last_stable'] + r['first_jump']) for r in rig], yerr=[0.5 * (r['first_jump'] - r['last_stable']) for r in rig],
                fmt='o', color=CP, ms=3.5, capsize=2, label='minimisation, rigid')
    fk = [(i, flx[(r['frac'], r['protocol'], r['sense'])]) for i, r in enumerate(rig) if (r['frac'], r['protocol'], r['sense']) in flx]
    ax.errorbar([i + 0.15 for i, _ in fk], [0.5 * (q['last_stable'] + q['first_jump']) for _, q in fk],
                yerr=[0.5 * (q['first_jump'] - q['last_stable']) for _, q in fk], fmt='s', color=CM, ms=3.5, capsize=2, label='minimisation, flexible')
    ax.set_xticks(xx); ax.set_xticklabels(lab, rotation=55, ha='right', rotation_mode='anchor', fontsize=6); ax.minorticks_off()
    ax.set_ylabel('Critical shear (GPa)'); ax.set_title('(c) Thresholds compared', loc='left'); ax.set_ylim(0.1, 1.32); ax.legend(fontsize=5.8, loc='upper right', ncol=1); ax.grid(True, alpha=0.4)
    save(fig, 'Fig7_validation')

# ================================================================ Fig. S1  LAMMPS-GUI chart images next to the redrawn exports
rows = [('guichart_opening.png', 'opening', 'E_ILPC', 'opening E(d), ILP+Coulomb (Fig. 2a)'),
        ('guichart_thresholds.png', 'thresholds', 'tc_ILPC_CTp', 'critical shear, +s constant tension (Fig. 3a)'),
        ('guichart_curvature.png', 'curvature', 'kT_0', 'transverse curvature at σ = 0 (Fig. 4b)'),
        ('guichart_pathe.png', 'pathe', 'E_rel', 'energy along e, relaxed gap (Fig. 2c)')]
fig, axs = plt.subplots(4, 2, figsize=(7.4, 10.2), gridspec_kw=dict(hspace=0.48, wspace=0.22))
for r, (png, which, col, ttl) in enumerate(rows):
    ax = axs[r, 0]; ax.imshow(imread(GD.G(png))); ax.axis('off'); ax.set_title(f'({chr(97 + 2 * r)}) LAMMPS-GUI chart', loc='left', fontsize=7.5)
    ax.text(0, -0.06, ttl, transform=ax.transAxes, fontsize=6.8, va='top')
    ax = axs[r, 1]; x, y = GD.chart(which)[col]; off = GD.MAN[GD.CSV[which]]['step_offset']
    ax.plot(x + off, y, '-' if len(x) > 60 else '-o', color=CP, lw=1.0, ms=2.5)
    ax.set_xlabel('Time step (as in the LAMMPS-GUI chart)', fontsize=7); ax.set_ylabel(col, fontsize=7)
    ax.set_title(f'({chr(98 + 2 * r)}) Redrawn from its CSV export', loc='left', fontsize=7.5); ax.grid(True, alpha=0.4)
save(fig, 'FigS1_gui_vs_python')
print('done')


