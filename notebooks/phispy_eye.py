"""Looks at a straightened building the way a person does, and counts golden rectangles.

1. Shapes    windows, doors, panels, bays: anything with four visible sides, plus rows and grids of equal windows.
2. Margins   a window with and without its frame is one shape. It may match with either outline.
3. Sequence  cut a square off a golden rectangle and a smaller golden rectangle is left. If a real edge runs along
             the cut, the building shows the next step of the sequence. Then the same question again, further in.
4. Points    1 for the rectangle alone, then 2, 3, 5 and 8 as the sequence gets deeper.

`target` can be any ratio. The same rules apply to all of them, which is what makes a fair comparison possible.
"""
import cv2
import numpy as np

import phispy_buildings as B
from phispy_parts import PHI, find_rectangles

POINTS = (0, 1, 2, 3, 5, 8)      # points for a sequence of 0, 1, 2... steps
TOLERANCE = .05                  # how far from the target a ratio may be
SIDE, GAP, CUT = .75, .2, .6     # share of a side that must be visible, longest hole in it, visible share of a cut
SMALLEST = 26                    # pixels, on a front that is 1200 wide


# --- 1. shapes ---------------------------------------------------------------------------------------
def contours(flat, near=4, far=28, crowded=3.6):
    """Edges without texture. The eye barely notices an edge between many similar parallel ones (boards, bricks, railings),
    which is called surround suppression, so an edge with a crowd on both sides is dropped."""
    g = cv2.GaussianBlur(cv2.cvtColor(B.boost(flat), cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    out = []
    for edge, turn in zip(B.edges(flat), (False, True)):
        d = np.abs(cv2.Sobel(g, cv2.CV_32F, int(turn), int(not turn)))
        if turn:
            edge, d = edge.T, d.T
        peak = (d >= np.roll(d, 1, 0)) & (d > np.roll(d, -1, 0)) & (edge > 0)       # one pixel per edge
        run = np.pad(np.where(peak, d, 0), ((far, far + 1), (0, 0))).cumsum(0)
        i = np.arange(d.shape[0]) + far
        before, after = run[i - near] - run[i - far], run[i + far] - run[i + near]
        crowd = np.minimum(before, after) / np.maximum(d, 1)
        crowd = cv2.blur(crowd.astype(np.float32), (25, 3))                          # judged along the edge, not per pixel
        kept = np.where(crowd < crowded, edge, 0).astype(np.uint8)
        kept = cv2.morphologyEx(kept, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))
        out.append(np.ascontiguousarray(kept.T if turn else kept))
    return out


def visible(flat):
    """Edge maps, slightly thickened, with running sums so that any stretch can be looked up at once."""
    level, upright = contours(flat)
    level = cv2.dilate(level, np.ones((5, 1), np.uint8)).astype(np.int32)
    upright = cv2.dilate(upright, np.ones((1, 5), np.uint8)).astype(np.int32)
    return dict(level=level, upright=upright, h=level.shape[0], w=level.shape[1],
                along=np.pad(level.cumsum(1), ((0, 0), (1, 0))), down=np.pad(upright.cumsum(0), ((1, 0), (0, 0))))


def _hole(line):
    """Longest missing stretch of a side, as a share of its length."""
    at = np.flatnonzero(np.concatenate([[1], line, [1]]))
    return (np.diff(at).max() - 1) / max(1, len(line))


def outlined(flat, e, most=110):
    """Rectangles with four visible sides."""
    level, upright = contours(flat)
    ys, xs = _positions(level, 1, most), _positions(upright, 0, most)
    out = []
    for i, a in enumerate(xs):
        for b in xs[i + 1:]:
            if b - a < SMALLEST:
                continue
            row = (e['along'][ys, b] - e['along'][ys, a]) / (b - a)
            y, s = ys[row >= SIDE], row[row >= SIDE]
            if len(y) < 2:
                continue
            H = y[None] - y[:, None]
            with np.errstate(divide='ignore', invalid='ignore'):
                left = (e['down'][y, a][None] - e['down'][y, a][:, None]) / H
                right = (e['down'][y, b][None] - e['down'][y, b][:, None]) / H
            for t, u in zip(*np.nonzero((H >= SMALLEST) & (left >= SIDE) & (right >= SIDE))):
                box = (int(a), int(y[t]), int(b), int(y[u]))
                x0, y0, x1, y1 = box
                sides = e['level'][y0, x0:x1], e['level'][y1, x0:x1], e['upright'][y0:y1, x0], e['upright'][y0:y1, x1]
                if max(map(_hole, sides)) <= GAP:
                    out.append((box, float(min(s[t], s[u], left[t, u], right[t, u]))))
    return out


def _positions(edge, axis, most):
    """Where straight edges run. Short ones count too, or small windows would be missed."""
    n = edge.shape[1 - axis] if axis == 0 else edge.shape[0]
    longest = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((1, SMALLEST) if axis == 1 else (SMALLEST, 1), np.uint8))
    p = np.convolve(longest.sum(axis).astype(float), [.25, .5, .25], 'same')
    out = []
    for i in np.argsort(-p):
        if p[i] < SMALLEST * .5 or len(out) >= most:
            break
        if all(abs(i - j) >= 4 for j in out):
            out.append(int(i))
    return np.array(sorted(o for o in out if o < n), int)


def groups(boxes, width=.15):
    """Rows, columns and grids of windows that look alike, which the eye reads as one shape."""
    b = np.array(boxes, float).reshape(-1, 4)
    if len(b) < 2:
        return []
    size, mid = b[:, 2:] - b[:, :2], (b[:, 2:] + b[:, :2]) / 2
    alike = lambda i, j: (abs(size[i] / size[j] - 1) < (width, .15)).all()

    def runs(ax):                                             # ax 0: rows, ax 1: columns
        left, out = set(range(len(b))), []
        while left:
            i = left.pop()
            mates = [i] + [j for j in left if alike(i, j) and abs(mid[i, 1 - ax] - mid[j, 1 - ax]) < .2 * size[i, 1 - ax]]
            left -= set(mates)
            mates = sorted(mates, key=lambda j: mid[j, ax])
            if len(mates) > 1:
                step = np.diff(mid[mates, ax])
                parts, start = [], 0                          # a wide gap starts a new group
                for k, s in enumerate(step):
                    if s > 1.6 * np.median(step):
                        parts.append(mates[start:k + 1]); start = k + 1
                out += [p for p in parts + [mates[start:]] if len(p) > 1]
        return out
    rows, cols = runs(0), runs(1)
    hull = lambda ids: tuple(int(v) for v in (*b[ids, :2].min(0), *b[ids, 2:].max(0)))
    out = [hull(r) for r in rows + cols]
    for i, r in enumerate(rows):                              # rows of equal width above each other form a grid
        grid = list(r)
        for q in sorted(rows[i + 1:], key=lambda q: mid[q, 1].mean()):
            if len(q) == len(r) and abs(mid[q, 0] - mid[r, 0]).max() < .3 * size[r[0], 0]:
                grid += q
                out.append(hull(grid))
    return out


def _pull(e, box, reach=4):
    """Moves each side of a box to the clearest edge close by. Returns the box and how visible its weakest side is."""
    x0, y0, x1, y1 = (int(v) for v in box)
    if x0 < 0 or y0 < 0 or x1 >= e['w'] or y1 >= e['h']:
        return box, 0

    def best(at, size, seen):
        c = np.arange(max(0, at - reach), min(size, at + reach + 1))
        v = seen(c) - .02 * abs(c - at)
        return int(c[v.argmax()])
    across = lambda c: (e['down'][y1, c] - e['down'][y0, c]) / (y1 - y0)
    level = lambda c: (e['along'][c, x1] - e['along'][c, x0]) / (x1 - x0)
    new = best(x0, e['w'], across), best(y0, e['h'], level), best(x1, e['w'], across), best(y1, e['h'], level)
    return new, float(min(across(np.array([new[0], new[2]])).min(), level(np.array([new[1], new[3]])).min()))


def twins(flat, e, boxes, alike=.62, seen=.45):
    """The eye expects repetition: every shape is searched for again elsewhere, also mirrored, whatever its proportion."""
    g = cv2.cvtColor(B.boost(flat), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    middle, _ = B.axis(flat)
    out = []
    for box in boxes:
        x0, y0, x1, y1 = box
        if x1 - x0 < .7 * e['w']:
            mirrored = int(2 * middle - x1), y0, int(2 * middle - x0), y1
            new, v = _pull(e, mirrored, 8)
            if v >= seen:
                out.append(new)
        t = g[y0 // 2:y1 // 2 + 1, x0 // 2:x1 // 2 + 1]
        if x1 - x0 > .35 * e['w'] or min(t.shape) < 12 or t.std() < 8:
            continue
        for picture in (t, t[:, ::-1]):
            m = cv2.matchTemplate(g, picture, cv2.TM_CCOEFF_NORMED)
            for _ in range(24):
                _, v, _, (x, y) = cv2.minMaxLoc(m)
                if v < alike:
                    break
                m[max(0, y - t.shape[0] // 2):y + t.shape[0] // 2 + 1, max(0, x - t.shape[1] // 2):x + t.shape[1] // 2 + 1] = -1
                new, v = _pull(e, (2 * x, 2 * y, 2 * x + x1 - x0, 2 * y + y1 - y0))
                if v >= seen:
                    out.append(new)
    return out


def same(box, others):
    """Is it the same shape, perhaps with its frame? Then the two overlap a lot, or sit around the same middle."""
    a, b = np.asarray(box, float), np.asarray(others, float).reshape(-1, 4)
    v = iou(a, b)
    size = np.minimum(a[2:] - a[:2], b[:, 2:] - b[:, :2])
    centred = (abs(a[:2] + a[2:] - b[:, :2] - b[:, 2:]) / 2 < .08 * size).all(1)
    return np.where((v > .75) | (centred & (v > .5)), v, 0)


def iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float).reshape(-1, 4)
    both = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None) * np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - both)


def shapes(flat, e=None, parts=None):
    """Every shape once, as a list of its possible outlines (with frame, without frame). No ratio is looked at here."""
    e = e or visible(flat)
    found = sorted(outlined(flat, e), key=lambda r: -r[1])
    windows = []
    for _, _, q in find_rectangles(flat):                     # small openings that stand out by their brightness
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        if min(x1 - x0, y1 - y0) >= SMALLEST and cv2.contourArea(q) > .9 * (x1 - x0) * (y1 - y0):
            windows.append((int(x0), int(y0), int(x1), int(y1)))
    parts = B.parts(flat) if parts is None else parts
    named = [tuple(int(v) for v in p[1]) for p in parts if p[0] in ('window', 'door', 'arch') and min(p[1][2] - p[1][0], p[1][3] - p[1][1]) >= SMALLEST]
    single = []
    for w in named + windows:
        if not single or iou(w, single).max() < .5:
            single.append(w)
    more = twins(flat, e, single + [r for r, _ in found])
    for w in more:                                            # twins of windows complete the rows
        if single and iou(w, single).max() < .3 and any(abs(np.subtract(w[2:], w[:2]) / np.subtract(q[2:], q[:2]) - 1).max() < .06 for q in single):
            single.append(w)
    columns = [tuple(int(v) for v in p[1]) for p in parts if p[0] == 'column']
    front = (2, 2, e['w'] - 3, e['h'] - 3)                    # the picture is cut to the building, so this is the whole front
    every = [(front, 'front')] + [(w, 'part') for w in named + windows] + [(g, 'group') for g in groups(single) + groups(columns, .6)] + [(r, 'outline') for r, _ in found] + [(w, 'twin') for w in more]
    out = []
    for box, kind in every:
        if out:
            near = same(box, [s['outlines'][0] for s in out])
            k = int(near.argmax())
            if near[k] > 0:
                if len(out[k]['outlines']) < 6 and iou(box, out[k]['outlines']).max() < .97:
                    out[k]['outlines'].append(tuple(box))
                continue
        out.append(dict(kind=kind, outlines=[tuple(box)]))
    return out


# --- 2. the sequence ----------------------------------------------------------------------------------
def ratio(box):
    w, h = box[2] - box[0], box[3] - box[1]
    return max(w, h) / max(1, min(w, h))


def sequence(e, box, target=PHI, tol=TOLERANCE, most=5):
    """The longest chain of cuts inside `box` that real edges follow: [(side cut off, position)...]. None if the box itself is off."""
    if abs(ratio(box) / target - 1) > tol:
        return None
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if most <= 1 or min(w, h) < 2 * SMALLEST:
        return []
    short, best = min(w, h), []
    keep = short / target                                     # the piece that is left has the same proportion again
    lo, hi = int(np.ceil(keep / (1 + tol))), int(np.floor(keep * (1 + tol)))
    for side in (('right', 'left') if w >= h else ('bottom', 'top')):
        at = np.arange(lo, hi + 1)
        at = {'right': x0 + at, 'left': x1 - at, 'bottom': y0 + at, 'top': y1 - at}[side]
        seen = (e['down'][y1, at] - e['down'][y0, at]) / h if w >= h else (e['along'][at, x1] - e['along'][at, x0]) / w
        if not len(seen) or seen.max() < CUT:
            continue
        p = int(at[seen.argmax()])
        rest = {'right': (x0, y0, p, y1), 'left': (p, y0, x1, y1), 'bottom': (x0, y0, x1, p), 'top': (x0, p, x1, y1)}[side]
        chain = [(side, p)] + (sequence(e, rest, target, tol, most - 1) or [])
        if len(chain) > len(best):
            best = chain
    return best


def look(e, found, target=PHI, tol=TOLERANCE):
    """Every shape with the target proportion, by its best outline: box, ratio, steps, cuts, points."""
    out = []
    for s in found:
        best = None
        for box in s['outlines']:
            c = sequence(e, box, target, tol)
            if c is not None:
                key = len(c), -abs(ratio(box) / target - 1)
                if best is None or key > best[0]:
                    best = key, dict(box=box, ratio=ratio(box), steps=len(c) + 1, cuts=c, kind=s['kind'], points=POINTS[len(c) + 1])
        if best:
            out.append(best[1])
    return sorted(out, key=lambda r: (-r['steps'], -(r['box'][2] - r['box'][0]) * (r['box'][3] - r['box'][1])))
