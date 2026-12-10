"""Read the data exported from / written by the LAMMPS-GUI runs (gui/ folder); figures are drawn from these only."""
import csv, json, os
import numpy as np

W = os.path.dirname(os.path.abspath(__file__))
G = lambda *a: os.path.join(W, 'gui', *a)
MAN = json.load(open(G('manifest.json')))
CSV = {'opening': 'in.gui_chart_opening.lmp', 'thresholds': 'in.gui_chart_thresholds.lmp', 'branches': 'in.gui_chart_branches.lmp',
       'curvature': 'in.gui_chart_curvature.lmp', 'envelope': 'in.gui_chart_envelope.lmp', 'paths': 'in.gui_chart_paths.lmp', 'pathe': 'in.gui_chart_pathe.lmp', 'imperf': 'in.gui_chart_imperf.lmp'}


def chart(which):
    """-> {column: (x, y)}: only the rows at the x values listed for that column (x in data units = step - offset)."""
    m = MAN[CSV[which]]; off = m['step_offset']
    rows = list(csv.reader(open(G(f'chart_{which}.csv'))))
    head = [h[2:] if h.startswith('v_') else h for h in rows[0]]
    data = np.array([[float(v) for v in r] for r in rows[1:]])
    x = np.round(data[:, 0] - off).astype(int)
    out = {}
    for k, name in enumerate(head[1:], 1):
        want = set(m['columns'][name]['x'])
        sel = np.array([xi in want for xi in x])
        out[name] = (x[sel].astype(float), data[sel, k])
    return out


def read_dump(path):
    L = open(path).read().split('\n')
    ia = next(i for i, l in enumerate(L) if l.startswith('ITEM: ATOMS'))
    names = L[ia].split()[2:]
    arr = np.array([list(map(float, l.split())) for l in L[ia + 1:] if l.strip()])
    return {n: arr[:, k] for k, n in enumerate(names)}

