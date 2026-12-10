"""Summarise the LAMMPS minimisation paths (out/path_*.dat) into out/paths.json.
in.traction_path.lmp stops immediately after the first load step at which the equilibrium is lost (jump of the relative
shift or gap above the step threshold, or a minimisation that cannot reach the force tolerance), so the last row is the
post-instability state and the row before it the last stable one. A run that reached tau_max without stopping has no jump.
usage: python summarize_paths.py thresholds_main.json"""
import json, os, re, sys
import numpy as np
W = os.path.dirname(os.path.abspath(__file__))
TH = json.load(open(sys.argv[1]))
ref = {(r['frac'], r['protocol'], r['sense']): r for r in TH['results']}
res = []
for f in sorted(os.listdir(os.path.join(W, 'out'))):
    m = re.match(r'path_(rigid|flex)_(constant|clamped)_([pm])_(\d+)\.dat$', f)
    if not m:
        continue
    model, prot, s, frac = m.group(1), m.group(2), 1 if m.group(3) == 'p' else -1, int(m.group(4))
    tc = ref[(frac, prot, s)]['tau_c']; taumax = tc * 1.5 + 0.05
    t = np.array([list(map(float, l.split())) for l in open(os.path.join(W, 'out', f)) if l.strip() and not l.startswith('#')])
    log = open(os.path.join(W, 'out', f'log.path_{model}_{prot}_{m.group(3)}_{frac}')).read()
    finished = 'PATH_END' in log
    stopped_early = finished and t[-1, 0] < taumax - 1e-6
    lo = float(t[-2, 0]) if stopped_early else None; hi = float(t[-1, 0]) if stopped_early else None
    res.append(dict(frac=frac, protocol=prot, sense=s, model='flexible' if model == 'flex' else 'rigid', ncell=8 if model == 'flex' else 1,
                    tau_hessian=tc, last_stable=lo, first_jump=hi, complete=finished,
                    u_at_last_stable=t[-2, 1:4].tolist() if stopped_early else None,
                    jump=(t[-1, 1:4] - t[-2, 1:4]).tolist() if stopped_early else None,
                    gap_initial=float(t[0, 3]), gap_last_stable=float(t[-2, 3]) if stopped_early else float(t[-1, 3]),
                    max_corrugation=float(t[:-1, 4].max()) if stopped_early else float(t[:, 4].max())))
    r = res[-1]
    print(f"{frac:3d}% {prot:8s} {'+' if s > 0 else '-'}s {r['model']:8s} Hessian {tc:.4f}  stable {lo}  jump {hi}  "
          f"{'(inside)' if stopped_early and lo <= tc + 1e-9 <= hi + 1e-9 else ''} {'' if finished else 'RUNNING'}")
json.dump(res, open(os.path.join(W, 'out', 'paths.json'), 'w'), indent=1)
