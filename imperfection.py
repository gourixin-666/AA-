"""Imperfection sensitivity of the symmetric (+e) threshold: critical shear for small misalignment angles phi.
Koiter's asymptotic law for an unstable-symmetric bifurcation predicts tau_c(0) - tau_c(phi) ~ phi^(2/3).
usage: python imperfection.py OUT.json"""
import json, math, sys
import numpy as np
from stability import Solver

S = Solver('ILP+Coul')
res = []
for f in (0, 50):
    sig = f / 100 * S.smax
    t0 = S.critical(sig, +1, 'constant', phi=0.0, tol=1e-6)['tau_c']
    for phid in (0.125, 0.25, 0.5, 1.0, 2.0, 3.75):
        r = S.critical(sig, +1, 'constant', phi=math.radians(phid), tol=1e-6)
        res.append(dict(frac=f, phi_deg=phid, tau_c=r['tau_c'], tau_c0=t0, drop=t0 - r['tau_c']))
        print(f'{f}% phi={phid:6.3f} tau_c={r["tau_c"]:.6f} drop={t0 - r["tau_c"]:.6f}', flush=True)
    rr = [r for r in res if r['frac'] == f]
    x = np.log([r['phi_deg'] for r in rr[:4]]); y = np.log([r['drop'] for r in rr[:4]])
    print(f'{f}%: log-log slope over phi = 0.125-1 deg: {np.polyfit(x, y, 1)[0]:.3f}')
json.dump(res, open(sys.argv[1], 'w'), indent=1)
