"""Rigid-layer h-BN bilayer (four atoms per primitive cell) evaluated with LAMMPS through its Python interface.

Coordinates of the upper layer relative to AA' stacking: q = (u_par, u_perp, d)
  u_par  : in-plane shift along e = (a1 + a2)/|a1 + a2|  (B-N bond / armchair direction, the applied shear direction)
  u_perp : in-plane shift perpendicular to e
  d      : interlayer distance
Energies are per primitive bilayer cell (eV), generalized forces are -dE/dq (eV/A). Tractions are converted with the
cell area A = sqrt(3)/2 a^2.
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# LAMMPS installation: environment variable LAMMPS_DIR, else the folder above this project (LAMMPS-GUI / Windows
# installer layout with bin\ and Python\ subfolders), else a pip-installed lammps module.
LMP = os.environ.get('LAMMPS_DIR', os.path.join(HERE, '..'))
if os.path.isdir(os.path.join(LMP, 'Python')):
    sys.path.insert(0, os.path.join(LMP, 'Python'))
if hasattr(os, 'add_dll_directory') and os.path.isdir(os.path.join(LMP, 'bin')):
    os.add_dll_directory(os.path.abspath(os.path.join(LMP, 'bin')))
import lammps  # noqa: E402

POT = os.path.join(HERE, 'Potentials')     # BNCH.ILP, BNC_MBD_bulk.ILP, BNC_TS_bulk.ILP (copied from LAMMPS/potentials)
EV_A3_TO_GPA = 160.21766208          # 1 eV/A^3 = 160.2 GPa
A_LAT = 2.50                         # lattice constant (A), as in the proposal
AREA = math.sqrt(3) / 2 * A_LAT ** 2  # A^2 per primitive cell

MODELS = {   # name: (ILP parameter file, include screened Coulomb term)
    'ILP+Coul': ('BNCH.ILP', True),
    'ILP': ('BNCH.ILP', False),
    'ILP(MBD-bulk)+Coul': ('BNC_MBD_bulk.ILP', True),
    'ILP(TS-bulk)+Coul': ('BNC_TS_bulk.ILP', True),
}


class Bilayer:
    def __init__(self, model='ILP+Coul', a=A_LAT, cutoff=16.0):
        self.a = a; self.area = math.sqrt(3) / 2 * a * a
        a1 = np.array([a, 0.0]); a2 = np.array([a / 2, a * math.sqrt(3) / 2])
        self.a1, self.a2 = a1, a2
        self.e = (a1 + a2) / np.linalg.norm(a1 + a2)
        self.p = np.array([-self.e[1], self.e[0]])
        self.bond = (a1 + a2) / 3.0
        ilp, coul = MODELS[model]
        L = lammps.lammps(cmdargs=['-log', 'none', '-screen', 'none', '-nocite'])
        self.L = L
        Lz = 100.0
        cmds = ['units metal', 'atom_style full', 'boundary p p p', 'atom_modify map array',
                f'region box prism 0 {a} 0 {a * math.sqrt(3) / 2} -{Lz / 2} {Lz / 2} {a / 2} 0 0 units box',
                'create_box 4 box', 'mass 1 10.811', 'mass 2 14.0067', 'mass 3 10.811', 'mass 4 14.0067']
        for c in cmds:
            L.command(c)
        # bottom layer (molecule 1): B at 0, N at bond; top layer (molecule 2, AA'): N above B, B above N
        bx, by = self.bond
        atoms = [(1, 1, 0.42, 0.0, 0.0, 0.0), (2, 1, -0.42, bx, by, 0.0), (3, 2, 0.42, bx, by, 3.3), (4, 2, -0.42, 0.0, 0.0, 3.3)]
        for t, mol, q, x, y, z in atoms:
            L.command(f'create_atoms {t} single {x} {y} {z} units box')
        L.command('set type 1 mol 1'); L.command('set type 2 mol 1'); L.command('set type 3 mol 2'); L.command('set type 4 mol 2')
        L.command('set type 1 charge 0.42'); L.command('set type 3 charge 0.42')
        L.command('set type 2 charge -0.42'); L.command('set type 4 charge -0.42')
        if coul:
            L.command(f'pair_style hybrid/overlay ilp/graphene/hbn {cutoff} 1 coul/shield {cutoff} 1')
            L.command(f'pair_coeff * * ilp/graphene/hbn {os.path.join(POT, ilp)} B N B N')
            L.command('pair_coeff 1 3 coul/shield 0.70')
            L.command('pair_coeff 1 4 coul/shield 0.69498201415576216335')
            L.command('pair_coeff 2 3 coul/shield 0.69498201415576216335')
            L.command('pair_coeff 2 4 coul/shield 0.69')
        else:
            L.command(f'pair_style hybrid/overlay ilp/graphene/hbn {cutoff} 1')
            L.command(f'pair_coeff * * ilp/graphene/hbn {os.path.join(POT, ilp)} B N B N')
        L.command('neighbor 2.0 bin'); L.command('neigh_modify every 1 delay 0 check yes one 10000 page 200000')
        L.command('group top molecule 2'); L.command('compute ftop top reduce sum fx fy fz')
        L.command('thermo_style custom step pe c_ftop[1] c_ftop[2] c_ftop[3]')
        L.command('run 0 post no')
        self.base = np.array([[0.0, 0.0, 0.0], [bx, by, 0.0], [bx, by, 0.0], [0.0, 0.0, 0.0]])
        self.neval = 0

    def _set(self, q):
        upar, uperp, d = q
        sh = upar * self.e + uperp * self.p
        x = self.L.numpy.extract_atom('x')
        tag = self.L.numpy.extract_atom('id')
        nloc = self.L.extract_global('nlocal')
        for i in range(nloc):
            k = int(tag[i]) - 1
            if k < 2:
                x[i, :] = self.base[k]
            else:
                x[i, 0] = self.base[k, 0] + sh[0]; x[i, 1] = self.base[k, 1] + sh[1]; x[i, 2] = d

    def eval(self, q):
        """-> energy (eV/cell) and generalized force -dE/dq (eV/A) for q = (u_par, u_perp, d)."""
        self._set(q)
        self.L.command('run 0 post no')
        self.neval += 1
        E = self.L.get_thermo('pe')
        f = self.L.numpy.extract_atom('f'); tag = self.L.numpy.extract_atom('id')
        F = np.zeros(3)
        for i in range(self.L.extract_global('nlocal')):
            if int(tag[i]) > 2:
                F += f[i, :3]
        return E, np.array([F[:2] @ self.e, F[:2] @ self.p, F[2]])

    def hessian(self, q, h=1e-3, free=(0, 1, 2)):
        """Hessian d2E/dq2 (eV/A^2) by central differences of the analytic forces, restricted to the free coordinates."""
        n = len(free); H = np.zeros((n, n))
        for j, c in enumerate(free):
            qp = np.array(q, float); qm = np.array(q, float)
            qp[c] += h; qm[c] -= h
            fp = self.eval(qp)[1]; fm = self.eval(qm)[1]
            H[:, j] = -(fp[list(free)] - fm[list(free)]) / (2 * h)
        return 0.5 * (H + H.T)

    def gpa(self, force_per_cell):
        return force_per_cell / self.area * EV_A3_TO_GPA

    def force(self, gpa):
        return gpa * self.area / EV_A3_TO_GPA


if __name__ == '__main__':
    for model in sys.argv[1:] or ['ILP+Coul']:
        B = Bilayer(model)
        ds = np.arange(2.8, 12.01, 0.005)
        E = []; Fz = []
        for d in ds:
            e, f = B.eval((0.0, 0.0, d)); E.append(e); Fz.append(f[2])
        E = np.array(E); Fz = np.array(Fz)
        i0 = np.argmin(E)
        # equilibrium gap from Fz = 0 near the minimum
        k = np.where(np.diff(np.sign(Fz)) != 0)[0][0]
        d0 = ds[k] - Fz[k] * (ds[k + 1] - ds[k]) / (Fz[k + 1] - Fz[k])
        e0, _ = B.eval((0, 0, d0)); einf, _ = B.eval((0, 0, 30.0))
        smax = (-Fz).max()          # largest attractive force (pulling back), eV/A per cell
        dmax = ds[np.argmax(-Fz)]
        W = (einf - e0) / B.area * 16.0218   # J/m^2
        print(f'{model:20s} d0 = {d0:.4f} A, E_b = {(einf - e0) * 1000 / 4:.2f} meV/atom, opening limit = {B.gpa(smax):.4f} GPa at d = {dmax:.3f} A, '
              f'work of separation = {W:.4f} J/m^2, evals {B.neval}')

