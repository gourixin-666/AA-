"""Two competing instabilities on the mirror-symmetric loading path (shear along +-e, u_perp = 0 by symmetry).
On this path the Hessian is block diagonal: the transverse curvature k_T = d2E/du_perp2 and the symmetric block in
(u_par, d) (constant tension) or u_par alone (clamped gap). tau_T: k_T = 0 (symmetry-breaking pitchfork, transverse
shift); tau_F: lowest eigenvalue of the symmetric block = 0 (fold, loss of the in-plane/opening equilibrium).
The first instability is min(tau_T, tau_F); the crossover is where tau_T = tau_F.
usage: python branches.py OUT.json"""
import json, sys
import numpy as np
from stability import Solver

S = Solver('ILP+Coul')
B = S.B


def branch(sig, sense, prot, dtau=0.01, tol=1e-6):
    free = [0, 2] if prot == 'constant' else [0]
    q = np.array([0.0, 0.0, S.gap_under_tension(sig)])
    t = lambda tau: np.array([B.force(sense * tau), 0.0, B.force(sig) if prot == 'constant' else 0.0])
    kT = lambda q: B.hessian(q, S.h, [1])[0, 0]
    ksym = lambda q: np.linalg.eigvalsh(B.hessian(q, S.h, free))[0]
    rows = []; tauT = None; tau = 0.0
    while True:
        qn, conv, _ = S.newton(q, t(tau), free)
        if not conv or abs(qn[0]) > 2.0:
            lo, hi = tau - dtau, tau; break
        a, b = kT(qn), ksym(qn)
        rows.append(dict(tau=tau, upar=qn[0], d=qn[2], kT=a, ksym=b))
        if b <= 0:
            lo, hi = tau - dtau, tau; break
        q = qn; tau += dtau
    # fold location by bisection on (converged and ksym > 0)
    qs = q.copy()
    while hi - lo > tol:
        mid = 0.5 * (lo + hi); qn, conv, _ = S.newton(qs, t(mid), free)
        if conv and ksym(qn) > 0: lo, qs = mid, qn
        else: hi = mid
    tauF = lo
    # transverse curvature crossing on the same symmetric branch (also inside the last interval before the fold)
    rows.append(dict(tau=tauF, upar=qs[0], d=qs[2], kT=kT(qs), ksym=ksym(qs)))
    kts = [r['kT'] for r in rows]
    idx = [i for i in range(1, len(rows)) if kts[i - 1] > 0 >= kts[i]]
    if idx:
        i = idx[0]; lo, hi = rows[i - 1]['tau'], rows[i]['tau']
        q = np.array([rows[i - 1]['upar'], 0.0, rows[i - 1]['d']])
        while hi - lo > tol:
            mid = 0.5 * (lo + hi); qn, conv, _ = S.newton(q, t(mid), free)
            if kT(qn) > 0: lo, q = mid, qn
            else: hi = mid
        tauT = lo
    return dict(sigma=sig, sense=sense, protocol=prot, tau_T=tauT, tau_F=tauF, path=rows)


if __name__ == '__main__':
    fr = sorted(set(list(range(0, 81, 10)) + [82, 84, 85, 86, 86.5, 87, 87.25, 87.5, 88, 89, 90, 92, 94, 95, 96, 98, 99]))
    out = []
    for f in fr:
        for sense in (1, -1):
            for prot in ('constant', 'clamped'):
                r = branch(f / 100 * S.smax, sense, prot); r['frac'] = f; out.append(r)
                print(f'{f:6.2f}% {prot:8s} {"+" if sense > 0 else "-"}s  tau_T={r["tau_T"]}  tau_F={r["tau_F"]:.5f}', flush=True)
    json.dump(dict(smax=S.smax, results=out), open(sys.argv[1], 'w'), indent=1)
