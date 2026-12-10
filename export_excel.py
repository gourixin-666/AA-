"""Write the data plotted in the figures and listed in the tables of the h-BN paper to an Excel workbook.
Sources: the LAMMPS-GUI exports and dumps in gui/ (the same files make_figures.py reads) and, for Tables 1-4, the
result files in out/ (via manuscript/results_hbn.py). usage: python export_excel.py OUT.xlsx"""
import json, math, os, sys
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
import gui_data as GD
sys.path.insert(0, os.path.join(GD.W, 'manuscript'))
import content as C

wb = Workbook(); wb.remove(wb.active); README = []


def sheet(name, title, header, rows, note=''):
    ws = wb.create_sheet(name[:31]); ws['A1'] = title; ws['A1'].font = Font(bold=True); r0 = 2
    if note:
        ws['A2'] = note; r0 = 3
    for k, h in enumerate(header, 1):
        ws.cell(row=r0, column=k, value=h).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(k)].width = max(10, min(32, len(str(h)) + 2))
    for i, row in enumerate(rows, r0 + 1):
        for k, v in enumerate(row, 1):
            if isinstance(v, (np.floating, np.integer)): v = v.item()
            if isinstance(v, str): v = v.replace('<b>', '').replace('</b>', '')
            ws.cell(row=i, column=k, value=v)
    ws.freeze_panes = ws.cell(row=r0 + 1, column=1); README.append((name, title, len(rows)))


def cols(chart, names, xconv, xname):
    """table with one x column and several series that share their x values."""
    c = GD.chart(chart); xs = sorted(set().union(*[set(c[n][0]) for n in names]))
    d = {n: dict(zip(*c[n])) for n in names}
    return [[xconv(x)] + [d[n].get(x) for n in names] for x in xs]


M = {'ILPC': 'ILP+Coulomb (reference)', 'ILP': 'ILP, no Coulomb', 'MBDC': 'bulk ILP (MBD)+Coulomb', 'TSC': 'bulk ILP (TS)+Coulomb'}
# Fig. 1 maps
n = 36
for name, lab in (('E_relaxed', 'stacking energy, relaxed gap (meV/atom)'), ('d_relaxed', 'relaxed interlayer distance (A)'),
                  ('E_clamped', 'stacking energy, clamped gap (meV/atom)')):
    d = GD.read_dump(GD.G(f'map_{name}.dump')); o = np.argsort(d['id'])
    x, y, q = (d[k][o][4 * n * n:5 * n * n] for k in ('x', 'y', 'q'))
    sheet(f'Fig1_{name}', f'Fig. 1  {lab} over one unit cell of in-plane shifts (36 x 36 grid)', ['i (along a1)', 'j (along a2)', 'u_x (A)', 'u_y (A)', lab],
          [[k // n, k % n, x[k], y[k], q[k]] for k in range(n * n)], f'Source: gui/map_{name}.dump (central tile). The figure repeats the cell periodically.')
sheet('Fig1_images', 'Fig. 1(a,b)  structure renders', ['panel', 'file'], [['(a)', 'gui/structure_top.0.png'], ['(b)', 'gui/structure_side.0.png']])
# Fig. 2
sheet('Fig2ab_opening', 'Fig. 2(a,b)  opening at AA\' stacking: energy (J/m^2) and normal traction (GPa)',
      ['d (A)'] + [f'E, {M[k]}' for k in M] + [f'sigma, {M[k]}' for k in M],
      cols('opening', [f'E_{k}' for k in M] + [f'sig_{k}' for k in M], lambda x: x / 1e4 + 2.90, 'd'), 'Source: gui/chart_opening.csv')
sheet('Fig2cd_shear_path', 'Fig. 2(c,d)  energy and shear stress along e', ['u_par (A)', 'dE relaxed gap (meV/atom)', 'dE clamped gap (meV/atom)',
      'tau relaxed (GPa)', 'tau clamped (GPa)', 'relaxed gap (A)'], cols('pathe', ['E_rel', 'E_cla', 'tau_rel', 'tau_cla', 'gap_rel'], lambda x: x / 1e4 - 1.45, 'u'),
      'Source: gui/chart_pathe.csv')
# Fig. 3
sheet('Fig3_thresholds', 'Fig. 3  critical shear (GPa) and soft-mode shares (%) vs tension (% of sigma_max), reference model',
      ['tension (%)', 'tau_c +s constant', 'tau_c +s clamped', 'tau_c -s constant', 'tau_c -s clamped', 'opening share +s', 'transverse share +s',
       'opening share -s', 'transverse share -s'],
      cols('thresholds', ['tc_ILPC_CTp', 'tc_ILPC_CGp', 'tc_ILPC_CTm', 'tc_ILPC_CGm', 'open_CTp', 'trans_CTp', 'open_CTm', 'trans_CTm'], lambda x: x / 100, 't'),
      'Source: gui/chart_thresholds.csv')
# Fig. 4
sheet('Fig4a_branches', 'Fig. 4(a)  tau_T (transverse curvature = 0) and tau_F (fold) on the mirror path (GPa)',
      ['tension (%)', 'tau_F +s constant', 'tau_T +s constant', 'tau_F -s constant', 'tau_F +s clamped', 'tau_T +s clamped', 'tau_F -s clamped'],
      cols('branches', ['tauF_CTp', 'tauT_CTp', 'tauF_CTm', 'tauF_CGp', 'tauT_CGp', 'tauF_CGm'], lambda x: x / 400, 't'),
      f'Source: gui/chart_branches.csv. Crossover (tau_T = tau_F, +s constant tension): {C.XO:.2f}% of sigma_max.')
keys = ['0', '50', '85', '87p25', '90', '95']
sheet('Fig4b_curvatures', 'Fig. 4(b)  curvatures on the +s mirror path, constant tension (eV/A^2 per cell)',
      ['tau (GPa)'] + [f'k_T at {k.replace("p", ".")}%' for k in keys] + [f'k_sym at {k.replace("p", ".")}%' for k in keys],
      cols('curvature', [f'kT_{k}' for k in keys] + [f'kS_{k}' for k in keys], lambda x: x / 1e4, 'tau'), 'Source: gui/chart_curvature.csv')
# Fig. 5
sheet('Fig5ab_direction', 'Fig. 5(a,b)  critical shear (GPa) and soft-mode shares (%) vs shear direction phi (constant tension)',
      ['phi (deg)'] + [f'{q} at {f}%' for f in (0, 50, 90) for q in ('tau_c', 'transverse share', 'opening share')],
      cols('envelope', [f'{p}_phi_{f}' for f in (0, 50, 90) for p in ('tc', 'perp', 'open')], lambda x: x / 100 * 3.75, 'phi'),
      'Source: gui/chart_envelope.csv. 0-60 deg is the irreducible sector; 120-330 deg are symmetry checks.')
sheet('Fig5c_imperfection', 'Fig. 5(c)  imperfection sensitivity of the +e threshold', ['phi (deg)', 'tau_c at 0%', 'tau_c(0) - tau_c(phi) at 0%',
      'tau_c at 50%', 'tau_c(0) - tau_c(phi) at 50%'], cols('imperf', ['tc_0', 'drop_0', 'tc_50', 'drop_50'], lambda x: x / 800, 'phi'),
      f'Source: gui/chart_imperf.csv. Log-log slopes (phi <= 1 deg): {C.SL0:.3f} (0%), {C.SL50:.3f} (50%).')
# Fig. 6
sheet('Fig6ab_models', 'Fig. 6(a,b)  critical shear (GPa), constant tension, four interlayer models',
      ['tension (% of model sigma_max)'] + [f'+s, {M[k]}' for k in M] + [f'-s, {M[k]}' for k in M],
      cols('thresholds', [f'tc_{k}_CTp' for k in M] + [f'tc_{k}_CTm' for k in M], lambda x: x / 100, 't'), 'Source: gui/chart_thresholds.csv')
OP = GD.chart('opening')
rows = []
for k in M:
    d = OP[f'sig_{k}'][0] / 1e4 + 2.90; s = OP[f'sig_{k}'][1]
    rows.append([M[k], -OP[f'E_{k}'][1].min(), s.max(), d[np.argmax(s)]])
sheet('Fig6c_opening', 'Fig. 6(c)  work of separation and opening limit (from the opening chart export, 0.01 A grid)',
      ['model', 'work of separation (J/m^2)', 'opening limit (GPa)', 'd at limit (A)'], rows,
      'Experiment (Rokni & Lu 2020): 0.326 +- 0.026 J/m^2 (normal force). Table 1 gives the refined values.')
# Fig. 7
if os.path.exists(GD.G('chart_paths.csv')):
    PA = GD.chart('paths')
    for k in sorted(PA):
        pass
    names = sorted(PA)
    sheet('Fig7ab_paths', 'Fig. 7(a,b)  relative shift u_par (A) vs applied shear (GPa), LAMMPS minimisation',
          ['tau (GPa)'] + names, cols('paths', names, lambda x: x / 2e4, 'tau'),
          'Columns u_<R|F>_<CT|CG>_<p|m>_<tension %>: R rigid, F flexible (Tersoff), CT constant tension, CG clamped gap. Source: gui/chart_paths.csv')
# tables
sheet('Table1', 'Table 1  ' + C.TCAP[1], [h.replace('<i>', '').replace('</i>', '').replace('_{', '_').replace('^{', '^').replace('}', '') for h in C.T1_HEAD], C.T1_ROWS)
sheet('Table2', 'Table 2  ' + C.TCAP[2], [h.replace('<i>', '').replace('</i>', '').replace('_{', '_').replace('}', '') for h in C.T2_HEAD], C.T2_ROWS)
sheet('Table3', 'Table 3  ' + C.TCAP[3], C.T3_HEAD, C.T3_ROWS)
if C.T4_ROWS:
    sheet('Table4', 'Table 4  ' + C.TCAP[4], [h.replace('<i>', '').replace('</i>', '').replace('_{', '_').replace('}', '') for h in C.T4_HEAD], C.T4_ROWS)
ws = wb.create_sheet('README', 0)
ws['A1'] = 'h-BN mixed-mode instability: data plotted in the figures and listed in the tables'; ws['A1'].font = Font(bold=True, size=12)
for k, l in enumerate(['Units: A, GPa, meV/atom, J/m^2, eV/A^2 per primitive cell. Tension in % of the opening limit of the model.',
                       'Data path: LAMMPS (Python interface and input scripts) -> LAMMPS-GUI (Charts CSV exports, dumps) -> this workbook and the figures.',
                       'verify_gui.py checks every exported value against the result files in out/.', ''], 2):
    ws.cell(row=k, column=1, value=l)
r0 = 7
for k, h in enumerate(['sheet', 'content', 'rows'], 1):
    ws.cell(row=r0, column=k, value=h).font = Font(bold=True)
for i, (a, b, c) in enumerate(README, r0 + 1):
    ws.cell(row=i, column=1, value=a); ws.cell(row=i, column=2, value=b); ws.cell(row=i, column=3, value=c)
ws.column_dimensions['A'].width = 22; ws.column_dimensions['B'].width = 120
wb.save(sys.argv[1]); print('wrote', sys.argv[1], len(wb.sheetnames), 'sheets')
