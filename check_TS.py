import json, os
import numpy as np
from hbn_core import Bilayer
W = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(W, 'out', 'thresholds_TS.json')))
print('d0', d['d0'], 'dmax', d['dmax'], 'smax', d['smax'])
for r in d['results']:
    if r['protocol'] == 'constant' and r['sense'] == 1:
        print(f"{r['frac']:3d}% dpre {r['dpre']:.4f} q_c {np.round(r['q'], 4)} eig {np.round(r['eig'], 5)}")
B = Bilayer('ILP(TS-bulk)+Coul')
for dd in (3.0, 3.2, 3.28, 3.4, 3.6, 3.85, 4.2, 5.0, 6.0, 8.0):
    e, f = B.eval((0, 0, dd)); print(f'd={dd:5.2f}  E={e:.6f}  sigma={B.gpa(-f[2]):8.4f} GPa')
# sliding barrier along e at a few gaps
for dd in (3.28, 3.6, 3.85):
    es = [B.eval((u, 0, dd))[0] for u in np.linspace(-1.45, 1.45, 59)]
    print(f'd={dd}: corrugation along e {1000 * (max(es) - min(es)) / 4:.3f} meV/atom')
