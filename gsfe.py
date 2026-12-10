"""Energy landscapes of the rigid AA' h-BN bilayer (LAMMPS energies through the Python interface).
1) opening curves E(d) and normal traction sigma(d) at AA' for every interlayer model;
2) generalized stacking-fault energy over one unit cell at the AA' equilibrium gap (clamped) and with the gap
   relaxed at every shift (zero normal traction), ILP + screened Coulomb model.
usage: python gsfe.py OUT.json"""
import json, sys
import numpy as np
from hbn_core import Bilayer, MODELS

out = {}
ds = np.round(np.arange(2.90, 8.001, 0.01), 4)
for m in MODELS:
    B = Bilayer(m)
    E, Fz = zip(*[(lambda r: (r[0], r[1][2]))(B.eval((0, 0, d))) for d in ds])
    einf = B.eval((0, 0, 40.0))[0]
    out.setdefault('opening', {})[m] = dict(d=ds.tolist(), E=[(e - einf) / B.area * 16.0217663 for e in E],   # J/m^2
                                             sigma=[B.gpa(-f) for f in Fz])                                       # GPa, tension > 0
    print(m, 'opening curve done', flush=True)

B = Bilayer('ILP+Coul')
d0 = 3.2650472320629915
n = 36
grid = []
for i in range(n + 1):
    for j in range(n + 1):
        s = i / n * B.a1 + j / n * B.a2
        upar, uperp = s @ B.e, s @ B.p
        Ec = B.eval((upar, uperp, d0))[0]
        # relaxed gap: minimise over d by Newton on the normal force
        d = d0
        for _ in range(30):
            f = B.eval((upar, uperp, d))[1][2]
            k = -(B.eval((upar, uperp, d + 1e-3))[1][2] - B.eval((upar, uperp, d - 1e-3))[1][2]) / 2e-3
            step = f / k
            d += max(-0.1, min(0.1, step))
            if abs(step) < 1e-9: break
        Er = B.eval((upar, uperp, d))[0]
        grid.append(dict(i=i, j=j, x=float(s[0]), y=float(s[1]), upar=float(upar), uperp=float(uperp), E_clamped=Ec, E_relaxed=Er, d_relaxed=d))
    print('row', i, flush=True)
E0c = min(g['E_clamped'] for g in grid); E0r = min(g['E_relaxed'] for g in grid)
for g in grid:
    g['dE_clamped_meV_atom'] = (g['E_clamped'] - E0c) * 1000 / 4
    g['dE_relaxed_meV_atom'] = (g['E_relaxed'] - E0r) * 1000 / 4
out['gsfe'] = dict(n=n, d0=d0, area=B.area, a=B.a, grid=grid)
# 1D path along e through AA' (the applied shear direction), relaxed gap
path = []
for u in np.round(np.arange(-1.45, 1.4501, 0.01), 4):
    d = d0
    for _ in range(30):
        f = B.eval((u, 0, d))[1][2]
        k = -(B.eval((u, 0, d + 1e-3))[1][2] - B.eval((u, 0, d - 1e-3))[1][2]) / 2e-3
        step = f / k; d += max(-0.1, min(0.1, step))
        if abs(step) < 1e-9: break
    e, F = B.eval((u, 0, d)); ec = B.eval((u, 0, d0))
    path.append(dict(u=float(u), E_relaxed=e, d=d, tau_relaxed=B.gpa(-F[0]), E_clamped=ec[0], tau_clamped=B.gpa(-ec[1][0])))
out['path_e'] = path
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print('done')
