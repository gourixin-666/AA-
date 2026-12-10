"""Check every value exported from / written by the LAMMPS-GUI runs against the result files (out/*.json, out/path_*.dat).
Expected values are recomputed here independently of make_gui_inputs.py. Exit code 1 on any mismatch or missing point."""
import json, os, re, sys
import numpy as np
import gui_data as GD

W = GD.W
J = lambda n: json.load(open(os.path.join(W, 'out', n)))
TOL = lambda v: 2e-6 * max(1.0, abs(v)) + 1e-12          # exports carry 7 significant digits
bad, rep, n_ok = [], [], 0


def compare(which, name, xs, ys):
    global n_ok
    got = dict(zip(*GD.chart(which)[name]))
    miss = 0; worst = 0.0
    for x, y in zip(xs, ys):
        if float(x) not in got:
            miss += 1; continue
        d = abs(got[float(x)] - y); worst = max(worst, d); n_ok += 1
        if d > TOL(y):
            bad.append(f'{which}/{name} x={x}: expected {y:.8g} got {got[float(x)]:.8g}')
    if miss:
        bad.append(f'{which}/{name}: {miss} points missing')
    rep.append((which, name, len(xs), miss, worst))


G = J('gsfe.json')
MODEL = {'ILP+Coul': 'ILPC', 'ILP': 'ILP', 'ILP(MBD-bulk)+Coul': 'MBDC', 'ILP(TS-bulk)+Coul': 'TSC'}
for m, c in G['opening'].items():
    xs = [round((d - 2.90) * 1e4) for d in c['d']]
    compare('opening', f'E_{MODEL[m]}', xs, c['E']); compare('opening', f'sig_{MODEL[m]}', xs, c['sigma'])
for tag, short in {'main': 'ILPC', 'noCoul': 'ILP', 'MBD': 'MBDC', 'TS': 'TSC'}.items():
    for r in J(f'thresholds_{tag}.json')['results']:
        if tag != 'main' and r['protocol'] == 'clamped':
            continue
        k = f"{'CT' if r['protocol'] == 'constant' else 'CG'}{'p' if r['sense'] > 0 else 'm'}"
        compare('thresholds', f'tc_{short}_{k}', [round(r['frac'] * 100)], [r['tau_c']])
        if tag == 'main' and r['protocol'] == 'constant':
            compare('thresholds', f'open_{k}', [round(r['frac'] * 100)], [100 * r['opening_share']])
            compare('thresholds', f'trans_{k}', [round(r['frac'] * 100)], [100 * r['transverse_share']])
for r in J('branches.json')['results']:
    k = f"{'CT' if r['protocol'] == 'constant' else 'CG'}{'p' if r['sense'] > 0 else 'm'}"
    compare('branches', f'tauF_{k}', [round(r['frac'] * 400)], [r['tau_F']])
    if r['tau_T'] is not None:
        compare('branches', f'tauT_{k}', [round(r['frac'] * 400)], [r['tau_T']])
    if r['protocol'] == 'constant' and r['sense'] == 1 and r['frac'] in (0, 50, 85, 87.25, 90, 95):
        key = str(r['frac']).replace('.', 'p')
        pts = [p for p in r['path'] if round(p['tau'] * 1e4) % 100 == 0]
        compare('curvature', f'kT_{key}', [round(p['tau'] * 1e4) for p in pts], [p['kT'] for p in pts])
        compare('curvature', f'kS_{key}', [round(p['tau'] * 1e4) for p in pts], [p['ksym'] for p in pts])
for r in J('envelope_a.json')['results'] + J('envelope_b.json')['results']:
    x = [round(r['phi_deg'] / 3.75) * 100]
    compare('envelope', f'tc_phi_{int(r["frac"])}', x, [r['tau_c']])
    compare('envelope', f'perp_phi_{int(r["frac"])}', x, [100 * r['transverse_share']])
    compare('envelope', f'open_phi_{int(r["frac"])}', x, [100 * r['opening_share']])
if os.path.exists(GD.G('chart_paths.csv')):
    for f in sorted(os.listdir(os.path.join(W, 'out'))):
        m = re.match(r'path_((rigid|flex)_(constant|clamped)_([pm])_(\d+))\.dat$', f)
        if not m:
            continue
        t = np.array([list(map(float, l.split())) for l in open(os.path.join(W, 'out', f)) if l.strip() and not l.startswith('#')])
        short = m.group(1).replace('constant', 'CT').replace('clamped', 'CG').replace('rigid', 'R').replace('flex', 'F')
        compare('paths', f'u_{short}', [round(x * 2e4) for x in t[:, 0]], list(t[:, 1]))
pe = G['path_e']; e0 = min(pe, key=lambda p: abs(p['u'])); xs = [round((p['u'] + 1.45) * 1e4) for p in pe]
compare('pathe', 'E_rel', xs, [(p['E_relaxed'] - e0['E_relaxed']) * 250 for p in pe])
compare('pathe', 'E_cla', xs, [(p['E_clamped'] - e0['E_clamped']) * 250 for p in pe])
compare('pathe', 'tau_rel', xs, [p['tau_relaxed'] for p in pe]); compare('pathe', 'tau_cla', xs, [p['tau_clamped'] for p in pe])
compare('pathe', 'gap_rel', xs, [p['d'] for p in pe])
for f in (0, 50):
    rr = [r for r in J('imperfection.json') if r['frac'] == f]
    compare('imperf', f'tc_{f}', [round(r['phi_deg'] * 800) for r in rr], [r['tau_c'] for r in rr])
    compare('imperf', f'drop_{f}', [round(r['phi_deg'] * 800) for r in rr], [r['drop'] for r in rr])
# maps: central tile of the GUI dumps against the grid in gsfe.json
g = G['gsfe']; n = g['n']; inner = [p for p in g['grid'] if p['i'] < n and p['j'] < n]
for name, key in (('E_clamped', 'dE_clamped_meV_atom'), ('E_relaxed', 'dE_relaxed_meV_atom'), ('d_relaxed', 'd_relaxed')):
    d = GD.read_dump(GD.G(f'map_{name}.dump')); o = np.argsort(d['id'])
    q = d['q'][o][4 * len(inner):5 * len(inner)]                 # tile (0, 0) is the fifth of the nine tiles
    diff = np.abs(q - np.array([p[key] for p in inner])).max(); n_ok += len(inner)
    if diff > 1e-8: bad.append(f'map {name}: max diff {diff}')
    rep.append(('map', name, len(inner), 0, diff))
for r in rep:
    print(f'{r[0]:10s} {r[1]:18s} points {r[2]:4d} missing {r[3]} max|diff| {r[4]:.2e}')
print(f'checked {n_ok} values;', 'ALL MATCH' if not bad else f'{len(bad)} PROBLEMS')
for b in bad[:20]: print('  ', b)
sys.exit(1 if bad else 0)


