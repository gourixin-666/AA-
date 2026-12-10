"""Print the threshold summary of the four interlayer models (out/thresholds_*.json)."""
import json, os
W = os.path.dirname(os.path.abspath(__file__))
for tag in ('main', 'noCoul', 'MBD', 'TS'):
    d = json.load(open(os.path.join(W, 'out', f'thresholds_{tag}.json')))
    R = {(r['frac'], r['protocol'], r['sense']): r for r in d['results']}
    print(f"{d['model']:20s} d0 = {d['d0']:.4f} A, opening limit = {d['smax']:.4f} GPa")
    for f in (0, 50, 80, 85, 90, 95, 99):
        a, b, c, e = R[(f, 'constant', 1)], R[(f, 'constant', -1)], R[(f, 'clamped', 1)], R[(f, 'clamped', -1)]
        print(f"  {f:3d}%  CT+ {a['tau_c']:.3f} (open {a['opening_share']:.2f}, perp {a['transverse_share']:.2f})  "
              f"CT- {b['tau_c']:.3f} (open {b['opening_share']:.2f})  CG+ {c['tau_c']:.3f}  CG- {e['tau_c']:.3f}  "
              f"+/- {a['tau_c'] / b['tau_c']:.2f}  CG+/CT+ {c['tau_c'] / a['tau_c']:.2f}")
