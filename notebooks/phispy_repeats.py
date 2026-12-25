"""A repeated pattern is one idea, so it counts once.   python notebooks/phispy_repeats.py

A row of forty equal windows shows symmetry and rhythm. The golden ratio is about recursion: a shape that holds a smaller copy
of itself. So golden rectangles of the same size count once when they stand at the same height or exactly above each other.
The same shape somewhere else, at another height and another width, counts again. Every other ratio gets the same rule.

Takes some minutes, so the notebook only reads repeats.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import phispy_eye as E
from phispy_parts import ROOT

ALIKE, IN_LINE = .10, .20       # sizes may differ by 10%, and middles by 20% of the size


def patterns(found):
    """Puts repeated rectangles together: [[the one that counts, its copies...], ...]."""
    if not found:
        return []
    b = np.array([r['box'] for r in found], float)
    size, mid = b[:, 2:] - b[:, :2], (b[:, 2:] + b[:, :2]) / 2
    group = list(range(len(found)))

    def top(i):
        while group[i] != i:
            i = group[i]
        return i
    for i in range(len(found)):
        for j in range(i):
            alike = (abs(size[i] / size[j] - 1) <= ALIKE).all()
            if alike and (abs(mid[i] - mid[j]) <= IN_LINE * np.minimum(size[i], size[j])).any():
                group[top(i)] = top(j)
    out = {}
    for i, r in enumerate(found):
        out.setdefault(top(i), []).append(r)
    return [sorted(g, key=lambda r: (-r['points'], abs(r['ratio'] / E.PHI - 1))) for g in out.values()]


def once(found):
    """The golden rectangles that count, each with the number of times it is repeated."""
    return [dict(g[0], times=len(g)) for g in patterns(found)]


def points(found):
    return sum(r['points'] for r in once(found))


def one(name):
    import cv2
    import torch
    import phispy_buildings as B
    from phispy_study import OTHERS, where
    torch.set_num_threads(3)
    flat = B.straighten(cv2.imread(str(ROOT / 'images' / where(name))), B.boxes()[name])[0]
    e = E.visible(flat)
    found = E.shapes(flat, e)
    looks = [E.look(e, found, g) for g in OTHERS]
    golden = E.look(e, found)
    return name, dict(before=sum(r['points'] for r in golden), others_before=[sum(r['points'] for r in f) for f in looks],
                      points=points(golden), others=[points(f) for f in looks])


if __name__ == '__main__':
    study = json.loads((ROOT / 'notebooks' / 'study.json').read_text(encoding='utf8'))
    out, res = ROOT / 'notebooks' / 'repeats.json', {}
    with ProcessPoolExecutor(2) as pool:
        for name, r in pool.map(one, study):
            res[name] = r
            print(len(res), 'of', len(study), flush=True)      # no results on the screen: the plan was written first
    out.write_text(json.dumps(res), encoding='utf8')
