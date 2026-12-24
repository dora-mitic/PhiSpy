"""The face model against points that people checked by hand, on 102 real faces.   python notebooks/real_faces.py

Faces: DeBruine & Jones (2017), Face Research Lab London Set, CC BY 4.0, https://doi.org/10.6084/m9.figshare.5047666
Every person signed consent for use in research. Photos stay in images/faces/ and are never uploaded or altered.
"""
import json

import numpy as np

import phispy_parts as P


def hand_points(tem):
    """The .tem file that comes with each photo: 189 points placed on the face and checked by people."""
    t = np.array([[float(v) for v in line.split()] for line in tem.read_text().splitlines()[1:190]])
    return dict(hairline=t[139], brows=t[[75, 76, 77, 78]].mean(0), eyes=t[[18, 22, 23, 27]].mean(0), nose=t[55],
                mouth=t[[96, 101]].mean(0), chin=t[129], left=t[110], right=t[113],
                mouth_l=t[87], mouth_r=t[93], nose_l=t[63], nose_r=t[68])


def run():
    from benchmark import corner_scores
    out = []
    for f in sorted((P.ROOT / 'images' / 'faces').glob('london_*.jpg')):
        pts = hand_points(f.with_suffix('.tem'))
        hand = dict(points=pts, usable=True, width_ok=True, hairline_ok=True)
        img = P.load(f)
        found = P.find_faces(img)
        v1, v2 = corner_scores(img)
        out.append(dict(face=f.stem, hand={k: float(v) for k, v in P.face_proportions(hand).items()},
                        model={k: float(v) for k, v in P.face_proportions(found[0]).items()} if found else {},
                        hand_cuts={k: v['at'] for k, v in P.face_cuts(hand).items()},
                        model_cuts={k: v['at'] for k, v in P.face_cuts(found[0]).items()} if found else {},
                        corners=float(v1), corners_corrected=float(v2)))
    return out


if __name__ == '__main__':
    (P.ROOT / 'notebooks' / 'real_faces.json').write_text(json.dumps(run(), indent=1), encoding='utf8')
