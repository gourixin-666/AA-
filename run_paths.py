"""Run in.traction_path.lmp (independent LAMMPS minimisation under applied tractions) for rigid layers (1 x 1 cell)
and flexible Tersoff layers (8 x 8 supercell), and compare the loss of the connected equilibrium with the Hessian
thresholds. usage: python run_paths.py thresholds.json OUT.json [only]   (only: e.g. flex_clamped, runs the tags that contain it)"""
import json, math, os, shutil, subprocess, sys
import numpy as np
W = os.path.dirname(os.path.abspath(__file__))
# LAMMPS executable: environment variable LMP_EXE, else lmp on the PATH, else ..\bin\lmp.exe next to this project
LMP = os.environ.get('LMP_EXE') or shutil.which('lmp') or os.path.join(W, '..', 'bin', 'lmp.exe')
TH = json.load(open(sys.argv[1]))
ref = {(r['frac'], r['protocol'], r['sense']): r for r in TH['results']}
cases = [(f, prot, s) for f in (0, 50, 90) for prot in ('constant', 'clamped') for s in (1, -1)]
res = []
for f, prot, s in cases:
    r = ref[(f, prot, s)]; sig = f / 100 * TH['smax']; tc = r['tau_c']
    for flex, n in ((0, 1), (1, 8)):
        data = os.path.join(W, f'bilayer_{n}x{n}_f{f}.data')
        subprocess.run([sys.executable, os.path.join(W, 'make_data.py'), str(n), f'{r["dpre"]:.8f}', data], check=True, capture_output=True)
        tag = f'{"flex" if flex else "rigid"}_{prot}_{"p" if s > 0 else "m"}_{f}'
        if len(sys.argv) > 3 and sys.argv[3] not in tag:
            continue
        dtau = 0.005; taumax = tc * 1.5 + 0.05
        args = [LMP, '-log', os.path.join(W, 'out', f'log.path_{tag}'), '-screen', 'none', '-var', 'data', data, '-var', 'sigma', f'{sig:.8f}',
                '-var', 'sense', str(s), '-var', 'dtau', str(dtau), '-var', 'tau0', f'{0.05 * math.floor(0.7 * tc / 0.05):.4f}',
                '-var', 'taumax', f'{taumax:.4f}', '-var', 'flex', str(flex),
                '-var', 'clamp', '1' if prot == 'clamped' else '0', '-var', 'tag', tag, '-in', os.path.join(W, 'in.traction_path.lmp')]
        if flex:
            args[1:1] = ['-sf', 'opt']
        subprocess.run(args, cwd=W, check=True)
        t = np.array([list(map(float, l.split())) for l in open(os.path.join(W, 'out', f'path_{tag}.dat')) if l.strip() and not l.startswith('#')])
        d = np.abs(np.diff(t[:, 1:4], axis=0)).max(axis=1)
        jumps = np.where(d > 0.05)[0]                    # the input stops right after the first jump of more than 0.05 A
        lo = float(t[jumps[0], 0]) if len(jumps) else None; hi = float(t[jumps[0] + 1, 0]) if len(jumps) else None
        res.append(dict(frac=f, protocol=prot, sense=s, model='flexible' if flex else 'rigid', ncell=n, tau_hessian=tc,
                        last_stable=lo, first_jump=hi, u_at_last_stable=t[jumps[0], 1:4].tolist() if len(jumps) else None,
                        max_corrugation=float(t[:(jumps[0] + 1) if len(jumps) else None, 4].max())))
        print(f'{f:3d}% {prot:8s} {"+" if s > 0 else "-"}s {res[-1]["model"]:8s}: Hessian {tc:.4f}, minimisation stable to {lo}, jump at {hi}, '
              f'corrugation {res[-1]["max_corrugation"]:.4f} A', flush=True)
json.dump(res, open(sys.argv[2], 'w'), indent=1)


