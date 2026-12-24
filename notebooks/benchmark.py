"""Old approach against the new ones, on pictures where the right answer is known.   python notebooks/benchmark.py

Every approach gets the same pictures: half contain a golden proportion (within 1%), half miss it by 8 to 30%.
"""
import json
import warnings

import cv2
import numpy as np

import phispy_buildings as B
import phispy_parts as P

PHI, TOL = P.PHI, .02
NEAR = np.array([PHI * .88, PHI * .92, PHI, PHI * 1.08, PHI * 1.12])  # phi and its neighbours


def corners(img):
    c = cv2.goodFeaturesToTrack(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 80, .01, 15)
    return np.empty((0, 2)) if c is None else c.reshape(-1, 2).astype(float)


def counts(p, ratios):
    """Same count as pairwise_ratio_matches() in phispy.ipynb, only faster."""
    i, j = np.triu_indices(len(p), 1)
    d = np.sort(np.hypot(*(p[i] - p[j]).T))
    d = d[d > 1e-9]
    return np.array([(np.searchsorted(d, d * r * (1 + TOL), 'right') - np.searchsorted(d, d * r * (1 - TOL), 'left')).sum() for r in ratios], float)


_null = {}


def corner_scores(img):
    """(version 1: z at phi, version 1 corrected: z at phi minus z at the neighbouring ratios)"""
    p, (h, w) = corners(img), img.shape[:2]
    key = len(p), round(w / h, 2)
    if key not in _null:
        g = np.random.default_rng(42)
        n = np.array([counts(np.column_stack([g.uniform(0, w, len(p)), g.uniform(0, h, len(p))]), NEAR) for _ in range(100)])
        _null[key] = n.mean(0), n.std(0)
    m, s = _null[key]
    z = (counts(p, NEAR) - m) / s
    return z[2], z[2] - z[[0, 1, 3, 4]].mean()


def face_score(img):
    """Measured face height : width, or None when no face is found."""
    faces = P.find_faces(img)
    return P.face_proportions(faces[0]).get('face height : face width') if faces else None


def rect_score(img):
    r = [max(a, b) / min(a, b) for a, b, _ in P.find_rectangles(img)]
    return float(np.median(r)) if r else None


def targets(n, g):
    """n golden proportions and n that are clearly something else."""
    off = g.uniform(.08, .30, n) * g.choice([-1, 1], n)
    return [(PHI * (1 + e), True) for e in g.uniform(-.01, .01, n)] + [(PHI * (1 + e), False) for e in off]


def face_pictures(n=30):
    """The Mona Lisa, stretched so that her face gets a chosen proportion. The truth is marked by hand."""
    img, m, g = cv2.imread(str(P.ROOT / 'images/paintings/Mona_Lisa.jpg'))[200:2400, 300:2500], P.hand_marks('Mona_Lisa.jpg'), np.random.default_rng(7)
    now = (m['chin'] - m['hairline']) / (m['right'] - m['left'])
    for r, golden in targets(n, g):
        s = np.sqrt(r / now)
        x = cv2.resize(img, (int(900 / s), int(900 * s)), interpolation=cv2.INTER_AREA)
        x = cv2.warpAffine(x, cv2.getRotationMatrix2D((x.shape[1] / 2, x.shape[0] / 2), g.uniform(-6, 6), 1), x.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        yield np.clip(x * g.uniform(.8, 1.2) + g.normal(0, 5, x.shape), 0, 255).astype(np.uint8), r, golden


def rect_pictures(n=60):
    """Computer-made facades: windows of one proportion, with random lines and noise around them."""
    g = np.random.default_rng(11)
    for r, golden in targets(n, g):
        x = np.full((700, 900, 3), 235, np.uint8)
        for _ in range(12):
            cv2.line(x, *[tuple(int(v) for v in g.uniform(0, [900, 700])) for _ in range(2)], (190, 190, 190), 1)
        for cx in (160, 450, 740):
            for cy in (190, 510):
                h = g.uniform(130, 215)
                w = h / r
                a = int(cx - w / 2 + g.uniform(-15, 15)), int(cy - h / 2 + g.uniform(-15, 15))
                cv2.rectangle(x, a, (int(a[0] + w), int(a[1] + h)), (60, 40, 40), -1)
        yield np.clip(x + g.normal(0, 6, x.shape), 0, 255).astype(np.uint8), r, golden


def leaning_pictures(n=30):
    """The same kind of facade, photographed from below and from the side: the camera is turned by up to 22 degrees."""
    g = np.random.default_rng(23)
    for x, (r, golden) in zip((p[0] for p in rect_pictures(n)), targets(n, np.random.default_rng(11))):
        h, w = x.shape[:2]
        size = 1200                                     # a camera with a square picture, aimed at the middle of the wall
        f = g.uniform(.8, 1.4) * size                   # a different, unknown lens every time, from wide to normal
        K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.]])
        R = cv2.Rodrigues(np.radians([g.uniform(8, 22), g.uniform(-10, 10), g.uniform(-2, 2)]))[0]
        wall = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.]])
        far = f * w / (.8 * size)                       # far enough that the wall fills most of the picture
        H = K @ np.column_stack([R[:, 0], R[:, 1], [0, 0, far]]) @ wall
        yield cv2.warpPerspective(x, H, (size, size), flags=cv2.INTER_AREA, borderValue=(235, 235, 235)), r, golden


def straight_score(img):
    flat = B.straighten(img, (0, 0, img.shape[1], img.shape[0]))[0]
    return rect_score(flat)


def auc(score, truth):
    """Chance that a golden picture gets a higher score than one that is not. 0.5 is a coin toss, 1 is perfect."""
    s, t = np.asarray(score), np.asarray(truth)
    a, b = s[t][:, None], s[~t][None]
    return float(((a > b) + .5 * (a == b)).mean())


def run():
    out = {}
    for name, pictures, measure in (('Faces (stretched Mona Lisa)', face_pictures, face_score), ('Windows (computer-made)', rect_pictures, rect_score),
                                    ('Leaning buildings (computer-made)', leaning_pictures, straight_score)):
        truth, real, v1, v2, new = [], [], [], [], []
        for img, r, golden in pictures():
            a, b = corner_scores(img)
            truth.append(golden); real.append(r); v1.append(a); v2.append(b); new.append(measure(img))
        t = np.array(truth)
        off = np.array([9 if m is None else abs(m / PHI - 1) for m in new])
        err = np.array([abs(m / r - 1) for m, r in zip(new, real) if m is not None])

        def row(score, yes):
            yes = np.asarray(yes)
            return dict(correct=float((yes == t).mean()), found=float(yes[t].mean()), false_alarms=float(yes[~t].mean()), auc=auc(score, t))
        out[name] = dict(pictures=len(t), measured=len(err), typical_error=float(np.median(err)), approaches={
            'Version 1: corner points': row(v1, np.array(v1) > 2),
            'Version 1, corrected baseline': row(v2, np.array(v2) > 2),
            'Version 2: named parts': row(-off, off <= P.CLOSE)})
    return out


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    res = run()
    (P.ROOT / 'notebooks' / 'benchmark.json').write_text(json.dumps(res, indent=2), encoding='utf8')
    print(json.dumps(res, indent=1))
