"""Straightens every building, looks at it with phispy_eye and saves the result.   python notebooks/phispy_study.py

Takes some minutes, so the notebook only reads study.json. Buildings already in there are skipped; delete the file to start over.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import phispy_buildings as B
import phispy_eye as E
from phispy_parts import ROOT

OTHERS = [float(v) for v in np.linspace(1.1, 2.6, 60)]      # the ratios phi has to compete with
FOLDERS = 'architecture', 'control', 'ranked', 'ordinary'


def where(name):
    return next(f'{f}/{name}.jpg' for f in FOLDERS if (ROOT / 'images' / f / f'{name}.jpg').exists())


def study(name):
    import torch
    torch.set_num_threads(2)
    file = where(name)
    img, box = cv2.imread(str(ROOT / 'images' / file)), B.boxes()[name]
    flat, crooked, angles, H = B.straighten(img, box)
    e = E.visible(flat)
    found = E.shapes(flat, e)
    cv2.imwrite(str(ROOT / 'images' / 'straightened' / f'{name}.jpg'), flat, [cv2.IMWRITE_JPEG_QUALITY, 90])
    steps = {str(t): E.look(e, found, tol=t / 100) for t in range(1, 11)}
    others = [sum(r['points'] for r in E.look(e, found, g)) for g in OTHERS]
    return name, dict(file=file, group=file.split('/')[0], crooked=crooked, angles=[float(a) for a in angles], map=H.tolist(),
                      shapes=len(found), found=steps, points=sum(r['points'] for r in steps['5']), others=others)


def plain(o):
    return o.item() if isinstance(o, np.generic) else str(o)


if __name__ == '__main__':
    out = ROOT / 'notebooks' / 'study.json'
    with ProcessPoolExecutor(min(6, os.cpu_count())) as pool:
        res = json.loads(out.read_text(encoding='utf8')) if out.exists() else {}
        for name, r in pool.map(study, [n for n in B.boxes() if n not in res]):
            res[name] = r
            print(name, r['shapes'], 'shapes', r['points'], 'points', flush=True)
    out.write_text(json.dumps(res, default=plain), encoding='utf8')
