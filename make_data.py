"""Write an AA'-stacked h-BN bilayer (n x n primitive cells, a = 2.50 A) as a LAMMPS data file (atom_style full).
Types: 1 B (bottom), 2 N (bottom), 3 B (top), 4 N (top); molecule 1 = bottom, 2 = top. Charges +-0.42 as in the
LAMMPS h-BN bilayer example.  usage: python make_data.py N d OUT.data"""
import math, sys
n, d, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
a = 2.50
a1 = (a, 0.0); a2 = (a / 2, a * math.sqrt(3) / 2); bond = ((a1[0] + a2[0]) / 3, (a1[1] + a2[1]) / 3)
atoms = []
for i in range(n):
    for j in range(n):
        ox, oy = i * a1[0] + j * a2[0], i * a1[1] + j * a2[1]
        atoms += [(1, 1, 0.42, ox, oy, 0.0), (1, 2, -0.42, ox + bond[0], oy + bond[1], 0.0),
                  (2, 3, 0.42, ox + bond[0], oy + bond[1], d), (2, 4, -0.42, ox, oy, d)]
L = [f"AA' h-BN bilayer {n}x{n} primitive cells, a = {a} A, d = {d} A", '', f'{len(atoms)} atoms', '4 atom types', '',
     f'0 {n * a1[0]:.10f} xlo xhi', f'0 {n * a2[1]:.10f} ylo yhi', '-50 50 zlo zhi', f'{n * a2[0]:.10f} 0 0 xy xz yz', '',
     'Masses', '', '1 10.811', '2 14.0067', '3 10.811', '4 14.0067', '', 'Atoms # full', '']
for k, (mol, t, q, x, y, z) in enumerate(atoms, 1):
    L.append(f'{k} {mol} {t} {q} {x:.10f} {y:.10f} {z:.10f}')
open(out, 'w').write('\n'.join(L) + '\n')
print(out, len(atoms), 'atoms')
