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
    left, right = t[[109, 110, 111, 125, 134]], t[[112, 113, 114, 133, 144]]        # the outline of the face, without the ears
    return dict(hairline=t[139], top=t[139], brows=t[[75, 76, 77, 78]].mean(0), eyes=t[[18, 22, 23, 27]].mean(0), nose=t[55],
                mouth=t[[96, 101]].mean(0), chin=t[129], left=left[left[:, 0].argmin()], right=right[right[:, 0].argmax()],
                mouth_l=t[87], mouth_r=t[93], nose_l=t[63], nose_r=t[68], lip_top=t[90], lip_bottom=t[106],
                eye_lo=t[18], eye_li=t[22], eye_ri=t[23], eye_ro=t[27], brow_lo=t[71], brow_li=t[76], brow_ri=t[77], brow_ro=t[82])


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
                        hand_sizes=P.face_sizes(hand), model_sizes=P.face_sizes(found[0]) if found else {},
                        corners=float(v1), corners_corrected=float(v2)))
    return out


if __name__ == '__main__':
    (P.ROOT / 'notebooks' / 'real_faces.json').write_text(json.dumps(run(), indent=1), encoding='utf8')
