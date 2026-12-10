"""First local instability of the AA'-connected equilibrium of a rigid h-BN bilayer under normal tension and shear.

For a normal traction sigma (tension > 0) and an in-plane shear traction tau applied along the direction
n(phi) = cos(phi) e + sin(phi) p (phi = 0: along e = (a1+a2)/|a1+a2|), equilibrium of the upper layer requires
    F(q) + A (tau cos(phi), tau sin(phi), sigma) = 0,   F = -dE/dq  (forces from LAMMPS),
with q = (u_par, u_perp, d) (constant tension) or q = (u_par, u_perp) at fixed d (clamped gap).
The path is followed from tau = 0 with Newton steps; the equilibrium is locally stable while the Hessian of E in the
free coordinates is positive definite. The critical shear tau_c is located by bisection on
'Newton converged on the connected branch AND lowest eigenvalue > 0'.
"""
import json, math, sys
import numpy as np
from hbn_core import Bilayer


class Solver:
    def __init__(self, model='ILP+Coul', h=1e-3):
        self.B = Bilayer(model); self.h = h
        self.d0, self.dmax, self.smax = self._opening()

    def _opening(self):
        B = self.B
        # equilibrium gap and opening limit (largest restoring normal force) on a fine grid + refinement
        ds = np.arange(3.0, 4.6, 0.002); fz = np.array([B.eval((0, 0, d))[1][2] for d in ds])
        k = np.where(np.diff(np.sign(fz)) != 0)[0][0]
        d0 = self._root(lambda d: B.eval((0, 0, d))[1][2], ds[k], ds[k + 1])
        km = np.argmin(fz)
        lo, hi = ds[max(km - 2, 0)], ds[min(km + 2, len(ds) - 1)]
        g = (math.sqrt(5) - 1) / 2
        for _ in range(60):                          # golden section on fz (minimum = largest attraction)
            a, b = hi - g * (hi - lo), lo + g * (hi - lo)
            if B.eval((0, 0, a))[1][2] < B.eval((0, 0, b))[1][2]: hi = b
            else: lo = a
        dmax = 0.5 * (lo + hi)
        smax = B.gpa(-B.eval((0, 0, dmax))[1][2])
        return d0, dmax, smax

    @staticmethod
    def _root(f, a, b, tol=1e-12):
        fa = f(a)
        for _ in range(200):
            m = 0.5 * (a + b); fm = f(m)
            if (fm > 0) == (fa > 0): a, fa = m, fm
            else: b = m
            if b - a < tol: break
        return 0.5 * (a + b)

    def gap_under_tension(self, sigma):
        """equilibrium gap on the stable branch (d0 <= d < dmax) for normal tension sigma (GPa) at zero shear."""
        if sigma <= 0: return self.d0
        Fs = self.B.force(sigma)
        return self._root(lambda d: self.B.eval((0, 0, d))[1][2] + Fs, self.d0, self.dmax)

    def newton(self, q, tapp, free, tol=1e-12, maxit=40):
        q = np.array(q, float); free = list(free)
        for it in range(maxit):
            r = self.B.eval(q)[1][free] + tapp[free]          # residual = net force on the free coordinates
            if np.max(np.abs(r)) < tol:
                return q, True, it
            H = self.B.hessian(q, self.h, free)
            try:
                dq = np.linalg.solve(H, r)
            except np.linalg.LinAlgError:
                return q, False, it
            step = np.max(np.abs(dq))
            if step > 0.05: dq *= 0.05 / step                   # trust region: no jumps to another branch
            q[free] += dq
        return q, False, maxit

    def state(self, q, free):
        H = self.B.hessian(q, self.h, list(free)); w, v = np.linalg.eigh(H)
        return w, v

    def critical(self, sigma, sense=+1, protocol='constant', phi=0.0, dtau=0.02, tol=1e-5, record=None):
        """critical shear magnitude (GPa) and data at the first local instability."""
        free = (0, 1, 2) if protocol == 'constant' else (0, 1)
        dpre = self.gap_under_tension(sigma)
        q = np.array([0.0, 0.0, dpre])
        tvec = lambda tau: np.array([self.B.force(sense * tau * math.cos(phi)), self.B.force(sense * tau * math.sin(phi)),
                                     self.B.force(sigma) if protocol == 'constant' else 0.0])
        stable = lambda w: w[0] > 0
        tau_ok, q_ok = 0.0, q.copy()
        w, v = self.state(q, free)
        if record is not None: record.append(self._row(sigma, sense, protocol, phi, 0.0, q, w, v, free))
        tau = 0.0
        while True:                                          # march
            tau_try = tau_ok + dtau
            qn, conv, _ = self.newton(q_ok, tvec(tau_try), free)
            if conv:
                w, v = self.state(qn, free)
                if record is not None: record.append(self._row(sigma, sense, protocol, phi, tau_try, qn, w, v, free))
            if conv and stable(w) and abs(qn[0]) < 2.5:
                tau_ok, q_ok = tau_try, qn
                if tau_ok > 20: raise RuntimeError('no instability found')
            else:
                lo, hi = tau_ok, tau_try; break
        while hi - lo > tol:                                 # bisection
            mid = 0.5 * (lo + hi)
            qn, conv, _ = self.newton(q_ok, tvec(mid), free)
            ok = False
            if conv:
                w, v = self.state(qn, free); ok = stable(w)
            if ok: lo, q_ok = mid, qn
            else: hi = mid
        w, v = self.state(q_ok, free)
        vec = np.zeros(3); vec[list(free)] = v[:, 0]
        return dict(sigma=sigma, sense=sense, protocol=protocol, phi=phi, tau_c=lo, q=q_ok.tolist(), dpre=dpre,
                    eig=w.tolist(), mode=vec.tolist(), opening_share=float(vec[2] ** 2), transverse_share=float(vec[1] ** 2),
                    shear_share=float(vec[0] ** 2), bracket=hi - lo)

    @staticmethod
    def _row(sigma, sense, protocol, phi, tau, q, w, v, free):
        vec = np.zeros(3); vec[list(free)] = v[:, 0]
        return dict(sigma=sigma, sense=sense, protocol=protocol, phi=phi, tau=tau, q=list(map(float, q)), eig=list(map(float, w)),
                    mode=vec.tolist())


if __name__ == '__main__':
    model = sys.argv[1] if len(sys.argv) > 1 else 'ILP+Coul'
    out = sys.argv[2] if len(sys.argv) > 2 else f'thresholds_{model}.json'
    fr = [0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 98, 99]
    S = Solver(model)
    print(f'{model}: d0 = {S.d0:.5f} A, opening limit {S.smax:.5f} GPa at d = {S.dmax:.5f} A')
    res, path = [], []
    for f in fr:
        sig = f / 100 * S.smax
        for prot in ('constant', 'clamped'):
            for sense in (+1, -1):
                r = S.critical(sig, sense, prot, record=path); r['frac'] = f; res.append(r)
                print(f'{f:3d}% sigma={sig:.4f} {prot:8s} {"+" if sense > 0 else "-"}s  tau_c={r["tau_c"]:.4f} GPa  '
                      f'mode par/perp/d = {r["shear_share"]:.3f}/{r["transverse_share"]:.3f}/{r["opening_share"]:.3f}  q={np.round(r["q"], 4)}', flush=True)
    json.dump(dict(model=model, d0=S.d0, dmax=S.dmax, smax=S.smax, area=S.B.area, results=res, path=path, evals=S.B.neval),
              open(out, 'w'), indent=1)
    print('evaluations', S.B.neval)
