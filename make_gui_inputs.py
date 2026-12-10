"""Write the LAMMPS-GUI inputs for the h-BN mixed-mode paper.

Chart inputs (run in LAMMPS-GUI, Charts window > File > Export data to CSV):
  in.gui_chart_opening.lmp     E(d) and sigma(d) of four interlayer models         x: step = (d - 2.90 A) x 10^4
  in.gui_chart_thresholds.lmp  critical shear vs normal tension, mode shares        x: step = tension (% of limit) x 100
  in.gui_chart_branches.lmp    transverse (tau_T) and fold (tau_F) branches          x: step = tension (%) x 400
  in.gui_chart_curvature.lmp   curvatures along the mirror path (+s, const. tension) x: step = tau (GPa) x 10^4
  in.gui_chart_envelope.lmp    critical shear vs shear direction phi                 x: step = phi / 3.75 deg x 100
  in.gui_chart_paths.lmp       LAMMPS minimisation paths (rigid / flexible)          x: step = tau (GPa) x 2 x 10^4
Image input (renders and dumps): in.gui_maps.lmp (stacking-energy maps, AA' bilayer structure).
The chart inputs replay computed values as thermo output; the first rows of each run are padding (see manifest).
"""
import json, math, os
import numpy as np
W = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(W, *a)
os.makedirs(P('gui'), exist_ok=True)
J = lambda n: json.load(open(P('out', n)))
HEAD = ['units           metal', 'atom_style      atomic', 'region          box block 0 10 0 10 0 10',
        'create_box      1 box', 'mass            1 1.0', 'pair_style      zero 2.0', 'pair_coeff      * *']
MAN = {}


def chart(fname, title, unit, stride, series, pad=6):
    steps = [s for _, d, _ in series for s, _ in d]
    nmin, nmax = min(steps), max(steps)
    off = pad * stride - nmin
    L = [f'# LAMMPS-GUI chart input: {title}', f'# x axis: {unit}; data x = step - {off}',
         f'# (the first {pad} rows are padding because the Charts window does not always keep the first rows of a run)',
         '# Run inside LAMMPS-GUI, open the Charts window, then File > Export data to CSV.'] + HEAD
    for name, data, _ in series:
        L.append(f'variable        {name} equal 0' + ''.join(f'{v:+.7g}*(step=={s + off})' for s, v in data))
    L += ['thermo_style    custom step ' + ' '.join(f'v_{n}' for n, _, _ in series),
          'thermo_modify   norm no format float %.7g', f'thermo          {stride}', f'run             {nmax + off + 4 * stride}']   # 4 trailing padding rows
    open(P(fname), 'w').write('\n'.join(L) + '\n')
    MAN[fname] = {'unit': unit, 'stride': stride, 'step_offset': off,
                  'columns': {n: {'source': src, 'steps': [d[0][0], d[-1][0]], 'n': len(d), 'x': [s for s, _ in d]} for n, d, src in series}}
    print(f'{fname}: {len(series)} columns, {nmin}..{nmax}')


TAG = {'main': 'ILPC', 'noCoul': 'ILP', 'MBD': 'MBDC', 'TS': 'TSC'}
MODEL = {'ILP+Coul': 'ILPC', 'ILP': 'ILP', 'ILP(MBD-bulk)+Coul': 'MBDC', 'ILP(TS-bulk)+Coul': 'TSC'}

# 1) opening curves
G = J('gsfe.json'); S = []
for m, c in G['opening'].items():
    xs = [round((d - 2.90) * 1e4) for d in c['d']]
    S.append((f'E_{MODEL[m]}', list(zip(xs, c['E'])), f'out/gsfe.json opening[{m}].E (J/m^2, relative to separated layers)'))
    S.append((f'sig_{MODEL[m]}', list(zip(xs, c['sigma'])), f'out/gsfe.json opening[{m}].sigma (GPa, tension > 0)'))
chart('in.gui_chart_opening.lmp', 'opening curves at AA\' stacking', 'step = (d - 2.90 A) x 10^4', 100, S)

# 2) thresholds
S = []
for tag, short in TAG.items():
    R = J(f'thresholds_{tag}.json')['results']
    for prot, pk in (('constant', 'CT'), ('clamped', 'CG')):
        for sense, sk in ((1, 'p'), (-1, 'm')):
            rr = sorted([r for r in R if r['protocol'] == prot and r['sense'] == sense], key=lambda r: r['frac'])
            if tag != 'main' and prot == 'clamped':
                continue
            S.append((f'tc_{short}_{pk}{sk}', [(round(r['frac'] * 100), r['tau_c']) for r in rr], f'out/thresholds_{tag}.json tau_c (GPa)'))
            if tag == 'main' and prot == 'constant':
                S.append((f'open_{pk}{sk}', [(round(r['frac'] * 100), 100 * r['opening_share']) for r in rr], 'opening share of the soft mode (%)'))
                S.append((f'trans_{pk}{sk}', [(round(r['frac'] * 100), 100 * r['transverse_share']) for r in rr], 'transverse share of the soft mode (%)'))
chart('in.gui_chart_thresholds.lmp', 'critical shear vs normal tension', 'step = tension (% of opening limit) x 100', 100, S)

# 3) branches
B = J('branches.json')['results']; S = []
for prot, pk in (('constant', 'CT'), ('clamped', 'CG')):
    for sense, sk in ((1, 'p'), (-1, 'm')):
        rr = sorted([r for r in B if r['protocol'] == prot and r['sense'] == sense], key=lambda r: r['frac'])
        S.append((f'tauF_{pk}{sk}', [(round(r['frac'] * 400), r['tau_F']) for r in rr], 'out/branches.json tau_F (fold of the symmetric block)'))
        T = [(round(r['frac'] * 400), r['tau_T']) for r in rr if r['tau_T'] is not None]
        if T:
            S.append((f'tauT_{pk}{sk}', T, 'out/branches.json tau_T (transverse curvature = 0)'))
chart('in.gui_chart_branches.lmp', 'competing transverse and fold branches', 'step = tension (% of opening limit) x 400', 100, S)

# 4) curvatures along the mirror path (+s, constant tension)
S = []
for f in (0, 50, 85, 87.25, 90, 95):
    r = next(r for r in B if r['protocol'] == 'constant' and r['sense'] == 1 and abs(r['frac'] - f) < 1e-9)
    key = str(f).replace('.', 'p')
    S.append((f'kT_{key}', [(round(p['tau'] * 1e4), p['kT']) for p in r['path'] if round(p['tau'] * 1e4) % 100 == 0], f'branches.json path kT (eV/A^2), {f}%'))
    S.append((f'kS_{key}', [(round(p['tau'] * 1e4), p['ksym']) for p in r['path'] if round(p['tau'] * 1e4) % 100 == 0], f'branches.json path lowest symmetric curvature (eV/A^2), {f}%'))
chart('in.gui_chart_curvature.lmp', 'curvatures along the mirror path, +s constant tension', 'step = tau (GPa) x 10^4', 100, S)

# 5) envelope
E = J('envelope_a.json')['results'] + J('envelope_b.json')['results']; S = []
for f in (0, 50, 90):
    rr = sorted([r for r in E if r['frac'] == f], key=lambda r: r['phi_deg'])
    S.append((f'tc_phi_{f}', [(round(r['phi_deg'] / 3.75) * 100, r['tau_c']) for r in rr], f'envelope tau_c (GPa), {f}%'))
    S.append((f'perp_phi_{f}', [(round(r['phi_deg'] / 3.75) * 100, 100 * r['transverse_share']) for r in rr], f'transverse share (%), {f}%'))
    S.append((f'open_phi_{f}', [(round(r['phi_deg'] / 3.75) * 100, 100 * r['opening_share']) for r in rr], f'opening share (%), {f}%'))
chart('in.gui_chart_envelope.lmp', 'critical shear vs shear direction (constant tension)', 'step = phi / 3.75 deg x 100', 100, S)

# 6) LAMMPS minimisation paths
S = []
for r in (J('paths.json') if os.path.exists(P('out', 'paths.json')) else []):
    tag = f'{"flex" if r["model"] == "flexible" else "rigid"}_{r["protocol"]}_{"p" if r["sense"] > 0 else "m"}_{r["frac"]}'
    t = [list(map(float, l.split())) for l in open(P('out', f'path_{tag}.dat')) if l.strip() and not l.startswith('#')]
    short = tag.replace('constant', 'CT').replace('clamped', 'CG').replace('rigid', 'R').replace('flex', 'F')
    S.append((f'u_{short}', [(round(x[0] * 2e4), x[1]) for x in t], f'out/path_{tag}.dat u_par (A)'))
if S: chart('in.gui_chart_paths.lmp', 'LAMMPS minimisation under applied tractions', 'step = tau (GPa) x 2 x 10^4', 100, S)
# 7) energy and restoring shear stress along the shear direction e (relaxed and clamped gap)
S = []
pe = G['path_e']; e0 = min(pe, key=lambda p: abs(p['u']))
xs = [round((p['u'] + 1.45) * 1e4) for p in pe]
S.append(('E_rel', list(zip(xs, [(p['E_relaxed'] - e0['E_relaxed']) * 250 for p in pe])), 'gsfe.json path_e E_relaxed (meV/atom, relative to AA\')'))
S.append(('E_cla', list(zip(xs, [(p['E_clamped'] - e0['E_clamped']) * 250 for p in pe])), 'gsfe.json path_e E_clamped (meV/atom)'))
S.append(('tau_rel', list(zip(xs, [p['tau_relaxed'] for p in pe])), 'gsfe.json path_e tau_relaxed (GPa)'))
S.append(('tau_cla', list(zip(xs, [p['tau_clamped'] for p in pe])), 'gsfe.json path_e tau_clamped (GPa)'))
S.append(('gap_rel', list(zip(xs, [p['d'] for p in pe])), 'gsfe.json path_e relaxed gap (A)'))
chart('in.gui_chart_pathe.lmp', 'energy and shear stress along e', 'step = (u_par + 1.45 A) x 10^4', 100, S)
# 8) imperfection sensitivity (small misalignment of the shear direction)
if os.path.exists(P('out', 'imperfection.json')):
    IM = J('imperfection.json'); S = []
    for f in (0, 50):
        rr = [r for r in IM if r['frac'] == f]
        S.append((f'tc_{f}', [(round(r['phi_deg'] * 800), r['tau_c']) for r in rr], f'imperfection.json tau_c (GPa), {f}%'))
        S.append((f'drop_{f}', [(round(r['phi_deg'] * 800), r['drop']) for r in rr], f'imperfection.json tau_c(0) - tau_c(phi) (GPa), {f}%'))
    chart('in.gui_chart_imperf.lmp', 'imperfection sensitivity of the +e threshold', 'step = phi (deg) x 800', 100, S)
json.dump(MAN, open(P('gui', 'manifest.json'), 'w'), indent=1)

# 7) maps and structure: particles at the in-plane shift (3 x 3 tiles), value stored as charge
g = G['gsfe']; a = g['a']; n = g['n']
a1 = np.array([a, 0.0]); a2 = np.array([a / 2, a * math.sqrt(3) / 2])
def write_map(name, key):
    pts = []
    for ti in (-1, 0, 1):
        for tj in (-1, 0, 1):
            for p in g['grid']:
                if p['i'] == n or p['j'] == n:          # periodic duplicates
                    continue
                s = np.array([p['x'], p['y']]) + ti * a1 + tj * a2
                pts.append((s[0], s[1], p[key]))
    xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
    L = [f'map {name}', '', f'{len(pts)} atoms', '1 atom types', '', f'{min(xs) - 0.2} {max(xs) + 0.2} xlo xhi',
         f'{min(ys) - 0.2} {max(ys) + 0.2} ylo yhi', '-1 1 zlo zhi', '', 'Masses', '', '1 1.0', '', 'Atoms # charge', '']
    L += [f'{k} 1 {v:.10g} {x:.8f} {y:.8f} 0.0' for k, (x, y, v) in enumerate(pts, 1)]
    os.makedirs(P('maps'), exist_ok=True)
    open(P('maps', f'{name}.data'), 'w').write('\n'.join(L) + '\n')
for name, key in (('E_clamped', 'dE_clamped_meV_atom'), ('E_relaxed', 'dE_relaxed_meV_atom'), ('d_relaxed', 'd_relaxed')):
    write_map(name, key)
L = ['# LAMMPS-GUI input: stacking-energy maps of the rigid AA\' h-BN bilayer (particles at the in-plane shift of the upper',
     '# layer, 3 x 3 periodic tiles, value stored as the atom charge) and renders of the AA\' bilayer structure.',
     '# Writes gui/map_<name>.dump and gui/*.png.']
for name in ('E_clamped', 'E_relaxed', 'd_relaxed'):
    L += ['clear', 'units           metal', 'atom_style      charge', 'boundary        p p p', f'read_data       maps/{name}.data',
          'pair_style      zero 0.01', 'pair_coeff      * *', 'neighbor        0.001 bin', 'variable        q atom q',
          f'write_dump      all custom gui/map_{name}.dump id x y q modify sort id format float %.10g',
          f'dump            m all image 1 gui/map_{name}.*.png v_q type size 1200 1050 view 0 0 zoom 1.6 box no 0.0 center s 0.5 0.5 0.5',
          'dump_modify     m backcolor white adiam 1 0.16 amap min max cf 0.0 4 min darkblue 0.33 cyan 0.66 yellow max red',
          'run             0 post no', 'undump          m']
L += ['clear', 'units           metal', 'atom_style      full', 'boundary        p p p', 'read_data       bilayer_8x8.data',
      'change_box      all z final -4 8 units box',
      'dump            t all image 1 gui/structure_top.*.png type type size 1400 1200 view 0 0 zoom 1.8 box yes 0.01',
      'dump_modify     t backcolor white boxcolor black acolor 1 pink acolor 2 blue acolor 3 orange acolor 4 cyan '
      'adiam 1 1.0 adiam 2 1.0 adiam 3 0.8 adiam 4 0.8',
      'dump            s all image 1 gui/structure_side.*.png type type size 1600 500 view 90 -90 zoom 3.0 box no 0.0',
      'dump_modify     s backcolor white acolor 1 pink acolor 2 blue acolor 3 orange acolor 4 cyan',
      'run             0 post no']
open(P('in.gui_maps.lmp'), 'w').write('\n'.join(L) + '\n')
print('wrote in.gui_maps.lmp and gui/manifest.json')




