"""Critical shear magnitude versus in-plane shear direction phi (constant tension), ILP + screened Coulomb model.
phi is measured from e = (a1+a2)/|a1+a2| (phi = 0: positive shear of the main study, phi = 180 deg: negative shear).
usage: python envelope.py FRACTIONS(comma, % of the opening limit) OUT.json"""
import json, math, sys
import numpy as np
from stability import Solver

fracs = [float(x) for x in sys.argv[1].split(',')]
# D3h symmetry of the AA' bilayer: mirror lines at 0, 60, 120 deg -> 0-60 deg is the irreducible range
# (phi = 0: +e; phi = 60 deg is equivalent to -e). Points outside it check the symmetry.
PHIS = list(np.arange(0.0, 60.001, 3.75)) + [120.0, 180.0, 240.0, 300.0, 330.0]
S = Solver('ILP+Coul')
res = []
for f in fracs:
    sig = f / 100 * S.smax
    for phid in PHIS:
        r = S.critical(sig, +1, 'constant', phi=math.radians(phid))
        r['frac'] = f; r['phi_deg'] = float(phid); res.append(r)
        print(f'{f:5.1f}% phi={phid:6.1f}  tau_c={r["tau_c"]:.4f}  share par/perp/d = {r["shear_share"]:.3f}/{r["transverse_share"]:.3f}/{r["opening_share"]:.3f}', flush=True)
json.dump(dict(smax=S.smax, results=res), open(sys.argv[2], 'w'), indent=1)
