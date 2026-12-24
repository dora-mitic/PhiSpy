"""PhiSpy, buildings: straighten the front so it faces you flat, sharpen its edges, find its golden rectangles.

Straightening undoes the camera's rotation. A rotation cannot change the building's proportions, which simply
dragging four corners into a rectangle would do.
"""
import json
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from phispy_parts import PHI, ROOT

EXACT = .015    # a rectangle is golden when its sides are within 1.5% of phi


def boxes():
    """Where the front of each building is in the original photo (left, top, right, bottom), marked by hand."""
    return json.loads((ROOT / 'notebooks' / 'fronts.json').read_text(encoding='utf8'))


# --- 1. straighten ----------------------------------------------------------------------------------
def boost(img):
    """Evens out light and shadow and raises local contrast, without blurring edges."""
    lab = cv2.cvtColor(cv2.bilateralFilter(img, 7, 40, 7), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(4, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def segments(img, box, longest=30):
    """Straight pieces of edge inside the box, as x1, y1, x2, y2."""
    s = cv2.createLineSegmentDetector().detect(cv2.cvtColor(boost(img), cv2.COLOR_BGR2GRAY))[0].reshape(-1, 4)
    n = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    m = (s[:, [0, 2]].mean(1), s[:, [1, 3]].mean(1))
    x0, y0, x1, y1 = box
    return s[(n > longest) & (m[0] > x0) & (m[0] < x1) & (m[1] > y0) & (m[1] < y1)]


def _camera(shape, focal):
    h, w = shape[:2]
    return np.array([[focal * max(h, w), 0, w / 2], [0, focal * max(h, w), h / 2], [0, 0, 1.]])


def _turn(K, angles):
    return K @ cv2.Rodrigues(np.asarray(angles, float))[0] @ np.linalg.inv(K)


def _apply(H, p):
    q = np.column_stack([p, np.ones(len(p))]) @ H.T
    return q[:, :2] / q[:, 2:]


def _tilts(H, s):
    a, b = _apply(H, s[:, :2]), _apply(H, s[:, 2:])
    d = b - a
    return np.arctan2(d[:, 1], d[:, 0])


LIMIT = np.radians([35, 25, 8])     # nobody photographs a front from further up, down or aside than this


def straighten(img, box, focal=1.0, width=1200):
    """(flat picture of the front, how crooked it was before and after in degrees, camera angles, the 3x3 map used)"""
    K, s = _camera(img.shape, focal), segments(img, box)
    t = _tilts(np.eye(3), s)
    off = lambda t: (t + np.pi / 4) % (np.pi / 2) - np.pi / 4     # distance from the nearest of horizontal / vertical
    keep = abs(off(t)) < np.radians(20)
    s, t = s[keep], t[keep]
    level = abs(np.cos(t)) > .7
    n = np.sqrt(np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))
    # horizontals and verticals count the same, however many there are of each
    n = np.where(level, n / max(1, np.sqrt((n[level] ** 2).sum())), n / max(1, np.sqrt((n[~level] ** 2).sum())))

    def cost(a):    # a stray line counts at most as much as one that is 1.5 degrees off
        return float((n ** 2 * np.minimum(abs(off(_tilts(_turn(K, a), s))), np.radians(1.5))).sum() + .002 * np.dot(a, a))

    # many camera angles are tried first, because starting from one guess can end in the wrong place
    starts = [np.radians([p, y, 0]) for p in range(-28, 29, 4) for y in range(-16, 17, 4)]
    fits = [least_squares(lambda a: np.append(off(_tilts(_turn(K, a), s)) * n, .03 * np.array(a)), a, bounds=(-LIMIT, LIMIT), loss='cauchy', f_scale=np.radians(.6) * np.median(n))
            for a in sorted(starts, key=cost)[:6]]
    fit = min(fits, key=lambda f: cost(f.x))
    H = _turn(K, fit.x)
    x0, y0, x1, y1 = box
    c = _apply(H, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    lo, hi = c.min(0), c.max(0)
    k = width / (hi - lo)[0]
    H = np.array([[k, 0, -k * lo[0]], [0, k, -k * lo[1]], [0, 0, 1]]) @ H
    flat = cv2.warpPerspective(img, H, (width, int(round((hi - lo)[1] * k))), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    crooked = [float(np.degrees(np.average(abs(off(_tilts(M, s))), weights=n))) for M in (np.eye(3), H)]
    return flat, crooked, np.degrees(fit.x), H


# --- 2. edges ---------------------------------------------------------------------------------------
def edges(flat):
    """Two maps: where there is a horizontal edge, and where a vertical one."""
    g = cv2.GaussianBlur(cv2.cvtColor(boost(flat), cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    on = cv2.Canny(g, 35, 90) > 0
    level, upright = on & (abs(gy) > 2.5 * abs(gx)), on & (abs(gx) > 2.5 * abs(gy))
    # keep only edges that go on for a while
    level = cv2.morphologyEx(cv2.dilate(level.astype(np.uint8), np.ones((3, 1))), cv2.MORPH_OPEN, np.ones((1, 15)))
    upright = cv2.morphologyEx(cv2.dilate(upright.astype(np.uint8), np.ones((1, 3))), cv2.MORPH_OPEN, np.ones((15, 1)))
    return level, upright


def lines(edge, axis, most=60, gap=6):
    """The strongest straight lines across the front: positions sorted, and how much of the front each one covers."""
    p = edge.mean(axis).astype(float)
    p = np.convolve(p, [.25, .5, .25], 'same')
    out = []
    for i in np.argsort(-p):
        if p[i] < .04 or len(out) >= most:
            break
        if all(abs(i - j) >= gap for j in out):
            out.append(int(i))
    out = np.array(sorted(out), int)
    return out, p[out] if len(out) else p[:0]


# --- 3. rectangles ----------------------------------------------------------------------------------
def rectangles(flat, support=.7, smallest=.05):
    """Every rectangle whose four sides each run along a real edge for at least `support` of their length."""
    level, upright = edges(flat)
    h, w = level.shape
    ys, _ = lines(level, 1)
    xs, _ = lines(upright, 0)
    if len(xs) < 2 or len(ys) < 2:
        return np.empty((0, 6))
    fat_l = cv2.dilate(level, np.ones((5, 1))).astype(np.int32)
    fat_u = cv2.dilate(upright, np.ones((1, 5))).astype(np.int32)
    along = np.pad(fat_l[ys].cumsum(1), ((0, 0), (1, 0)))             # line, x
    down = np.pad(fat_u[:, xs].cumsum(0), ((1, 0), (0, 0)))           # y, line
    out = []
    for a in range(len(xs)):
        for b in range(a + 1, len(xs)):
            W = xs[b] - xs[a]
            if W < smallest * w:
                continue
            row = (along[:, xs[b]] - along[:, xs[a]]) / W             # support of each horizontal line on this width
            good = np.flatnonzero(row >= support)
            for i, t in enumerate(good):
                for u in good[i + 1:]:
                    H = ys[u] - ys[t]
                    if H < smallest * w:
                        continue
                    l, r = (down[ys[u], [a, b]] - down[ys[t], [a, b]]) / H
                    if min(l, r) >= support:
                        out.append((xs[a], ys[t], xs[b], ys[u], max(W / H, H / W), min(row[t], row[u], l, r)))
    return np.array(out, float).reshape(-1, 6)


def distinct(rects, same=.8):
    """Drops near copies, keeping the best supported and largest one."""
    if not len(rects):
        return rects
    area = (rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])
    keep = []
    for i in np.argsort(-(rects[:, 5] * area ** .25)):
        r = rects[i]
        for j in keep:
            q = rects[j]
            both = max(0, min(r[2], q[2]) - max(r[0], q[0])) * max(0, min(r[3], q[3]) - max(r[1], q[1]))
            if both / (area[i] + area[j] - both) > same:
                break
        else:
            keep.append(i)
    return rects[keep]


def axis(flat):
    """Where the building's own mirror line is, as x, and how well the two halves match (0 to 1)."""
    level, upright = edges(flat)
    m = cv2.GaussianBlur((level | upright).astype(np.float32), (0, 0), 3)
    m -= m.mean()
    w = m.shape[1]
    best = 0., w / 2
    for c in np.arange(.4 * w, .6 * w, 1):
        half = int(min(c, w - c)) - 2
        a, b = m[:, int(c) - half:int(c)], m[:, int(c):int(c) + half][:, ::-1]
        best = max(best, (float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum())), c))
    return best[1], best[0]


def closed(rects, flat, reach=.12):
    """Is it a shape of its own? 1 when the edges stop or turn at the corners, 0 when they run straight on."""
    if not len(rects):
        return np.zeros(0)
    level, upright = [cv2.dilate(e, np.ones(k)).astype(float) for e, k in zip(edges(flat), ((5, 1), (1, 5)))]
    h, w = level.shape
    out = []
    for x0, y0, x1, y1 in rects[:, :4].astype(int):
        dx, dy, go = max(8, int((x1 - x0) * reach)), max(8, int((y1 - y0) * reach)), []
        for y in (y0, y1):
            go += [level[y, max(0, x0 - dx):max(1, x0 - 4)].mean() if x0 > 12 else 0, level[y, x1 + 4:x1 + dx].mean() if x1 + 12 < w else 0]
        for x in (x0, x1):
            go += [upright[max(0, y0 - dy):max(1, y0 - 4), x].mean() if y0 > 12 else 0, upright[y1 + 4:y1 + dy, x].mean() if y1 + 12 < h else 0]
        out.append(1 - np.nan_to_num(np.mean(go)))
    return np.array(out)


def golden(rects):
    return rects[abs(rects[:, 4] / PHI - 1) <= EXACT] if len(rects) else rects


# --- 4. named parts ---------------------------------------------------------------------------------
_dino = {}
DROP = {'balcony', 'tower', 'dome', 'pediment'}   # found, but not rectangles
PARTS = ('window', 'door', 'column', 'arch', 'pediment', 'balcony', 'dome', 'tower')


def parts(flat, sure=.3):
    """Windows, doors, columns... found by Grounding DINO, with each box pulled onto the nearest real edges."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    if not _dino:
        name = 'IDEA-Research/grounding-dino-tiny'
        _dino['p'], _dino['m'] = AutoProcessor.from_pretrained(name), AutoModelForZeroShotObjectDetection.from_pretrained(name).eval()
    rgb = cv2.cvtColor(flat, cv2.COLOR_BGR2RGB)
    x = _dino['p'](images=rgb, text='. '.join(PARTS) + '.', return_tensors='pt')
    with torch.no_grad():
        y = _dino['m'](**x)
    res = _dino['p'].post_process_grounded_object_detection(y, x['input_ids'], threshold=sure, text_threshold=.25, target_sizes=[rgb.shape[:2]])[0]
    level, upright = edges(flat)
    h, w = level.shape
    out = []
    for box, score, name in zip(res['boxes'].numpy(), res['scores'].numpy(), res.get('text_labels', res['labels'])):
        name = next((n for n in PARTS if n in str(name)), None)
        x0, y0, x1, y1 = box
        if not name or x1 - x0 > .9 * w or min(x1 - x0, y1 - y0) < 12:
            continue
        ax, ay = max(4, .08 * (x1 - x0)), max(4, .08 * (y1 - y0))

        def snap(e, at, span, reach):   # e: rows are candidate positions
            lo, hi = int(max(0, at - reach)), int(min(len(e), at + reach + 1))
            on = e[lo:hi, int(max(0, span[0])):int(span[1])].mean(1)
            on = on - .3 * abs(np.arange(lo, hi) - at) / reach
            return lo + int(on.argmax()) if len(on) and on.max() > .2 else float(at)
        nx0, nx1 = snap(upright.T, x0, (y0, y1), ax), snap(upright.T, x1, (y0, y1), ax)
        ny0, ny1 = snap(level, y0, (x0, x1), ay), snap(level, y1, (x0, x1), ay)
        r = max(nx1 - nx0, ny1 - ny0) / max(1, min(nx1 - nx0, ny1 - ny0))
        if not any(n == name and abs(nx0 - q[0]) + abs(ny0 - q[1]) + abs(nx1 - q[2]) + abs(ny1 - q[3]) < .3 * (x1 - x0 + y1 - y0) for n, q, *_ in out):
            out.append((name, (nx0, ny0, nx1, ny1), float(r), float(score)))
    return out


# --- 5. everything together -------------------------------------------------------------------------
def overlap(a, b):
    both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def study(name, show=4):
    group = 'control' if name.startswith('Ordinary') else 'architecture'
    img = cv2.imread(str(ROOT / 'images' / group / f'{name}.jpg'))
    box = boxes()[name]
    flat, crooked, angles, H = straighten(img, box)
    # the lens is unknown, so the width : height of the front is worked out for a wide and a long lens too
    lens = [(lambda f: f.shape[1] / f.shape[0])(straighten(img, box, f)[0]) for f in (.75, 1, 1.5)]
    x, match = axis(flat)
    r = rectangles(flat, .5)
    centred = abs((r[:, 0] + r[:, 2]) / 2 - x) < 9
    keep = centred | (r[:, 5] >= .7)      # a rectangle around the building's own axis needs a little less edge
    r, centred = r[keep], centred[keep]
    whole = closed(r, flat)
    size = np.sqrt((r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1]) / flat.shape[0] / flat.shape[1])
    order = np.argsort(-(r[:, 5] + .6 * whole + .35 * centred + .25 * size))
    distinct_, best = [], []
    for i in order:                       # near copies of a better rectangle are dropped, whatever their ratio
        if len(distinct_) < 400 and all(overlap(r[i], r[j]) < .8 for j in distinct_):
            distinct_.append(i)
        if abs(r[i, 4] / PHI - 1) <= EXACT and len(best) < show and all(overlap(r[i], r[j]) < .5 for j in best):
            best.append(i)
    found = [p for p in parts(flat) if p[0] not in DROP]
    out = ROOT / 'images' / 'straightened'
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / f'{name}.jpg'), flat, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return dict(group=group, crooked=crooked, angles=[float(a) for a in angles], map=H.tolist(), lens=lens, axis=float(x), match=match,
                ratios=[float(r[i, 4]) for i in distinct_],
                golden=[dict(box=[int(v) for v in r[i, :4]], ratio=float(r[i, 4]), centred=bool(centred[i])) for i in best],
                parts=[dict(name=n, box=[int(v) for v in b], ratio=q) for n, b, q, _ in found])


if __name__ == '__main__':
    res = {}
    for name in boxes():
        res[name] = study(name)
        print(name, len(res[name]['ratios']), 'rectangles', flush=True)
    (ROOT / 'notebooks' / 'buildings.json').write_text(json.dumps(res), encoding='utf8')
