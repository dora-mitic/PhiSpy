"""PhiSpy 2: finds real parts (hairline, brows, mouth, elbow...) with ML models and measures their proportions.

The models only answer "where is the mouth?". They are never asked about the golden ratio, the ratio is
plain arithmetic on the points they return.
"""
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

PHI = (1 + math.sqrt(5)) / 2
ROOT = Path(__file__).resolve().parent.parent
GOLDEN, CLOSE = 0.03, 0.06   # within 3% of phi, within 6%: fixed before looking at any result
HIDDEN = .02                  # how much of a cheek may be out of sight, as a share of the face width
RED, GOLD, BLUE = '#a8324a', '#e0a100', '#2a78d6'


# --- models -----------------------------------------------------------------------------------------
_loaded = {}


def _model(name):
    if name not in _loaded:
        def base(f):  # passed as bytes, because MediaPipe cannot open paths with letters such as č or ž
            return BaseOptions(model_asset_buffer=(ROOT / 'models' / f).read_bytes())
        if name == 'face':
            m = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=base('face_landmarker.task'), num_faces=10, output_facial_transformation_matrixes=True,
                min_face_detection_confidence=.3, min_face_presence_confidence=.3))
        elif name == 'pose':
            m = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=base('pose_landmarker_heavy.task'), num_poses=5,
                min_pose_detection_confidence=.3, min_pose_presence_confidence=.3))
        elif name == 'hand':
            m = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=base('hand_landmarker.task'), num_hands=1, min_hand_detection_confidence=.2))
        else:
            m = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=base('selfie_multiclass_256x256.tflite'), output_category_mask=True))
        _loaded[name] = m
    return _loaded[name]


def _mp(img):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy())


def load(path, size=1400):
    """Reads a picture and brings its longer side to `size`, so results do not depend on resolution."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    k = size / max(img.shape)
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


# --- faces ------------------------------------------------------------------------------------------
def find_faces(img):
    """Faces with named points. Each: points, turned (degrees), width_ok, hairline_ok."""
    h, w = img.shape[:2]
    res = _model('face').detect(_mp(img))
    faces = []
    for lms, matrix in zip(res.face_landmarks, res.facial_transformation_matrixes):
        q = np.array([(p.x * w, p.y * h) for p in lms])
        turned = abs(math.degrees(math.asin(np.clip(np.asarray(matrix)[0, 2], -1, 1))))
        # the hairline comes from a second model that labels every pixel as hair, face skin, body skin, clothes...
        c, s = q.mean(0), int(np.ptp(q, 0).max() * 1.1)
        x0, y0 = np.maximum(0, (c - s).astype(int))
        crop = img[y0:y0 + 2 * s, x0:x0 + 2 * s].copy()
        mask = np.squeeze(_model('segment').segment(_mp(crop)).category_mask.numpy_view())
        brow, chin = q[[55, 107, 285, 336]].mean(0), q[152]   # middle of the inner ends of both brows
        up = (brow - chin) / np.linalg.norm(brow - chin)
        hairline, ends_in = brow, None
        for step in range(int(2 * s)):
            p = brow + up * step
            i, j = int(p[1] - y0), int(p[0] - x0)
            if not (0 <= i < mask.shape[0] and 0 <= j < mask.shape[1]):
                break
            if mask[i, j] != 3:      # 3 = face skin
                ends_in = int(mask[i, j])
                break
            hairline = p
        # a fringe is not a hairline: if hair starts below the model's own top of the face, the hairline is hidden
        hidden = np.dot(hairline - q[10], up) < 0
        # the margins of the face: the widest points of its outline without the ears, and the chin
        side = np.array([-up[1], up[0]]) * (1 if up[1] < 0 else -1)
        across = (q[:468] - chin) @ side
        left, right = q[across.argmin()], q[across.argmax()]
        # the model also guesses at a cheek that hair or a turned head hides, so a side ends where the skin can no longer be seen
        seen = []
        for way in (-1, 1):
            far = []
            for t in np.linspace(0, 1, 15):
                mid, last = brow * (1 - t) + (q[13] + q[14]) / 2 * t, 0
                for step in range(int(2 * s)):
                    p = mid + way * side * step
                    i, j = int(p[1] - y0), int(p[0] - x0)
                    if not (0 <= i < mask.shape[0] and 0 <= j < mask.shape[1]) or mask[i, j] != 3:
                        break
                    last = float((p - chin) @ side)
                far.append(last * way)
            seen.append(max(far) * way)
        wide = np.ptp(across)
        if seen[0] - across.min() > HIDDEN * wide:
            left = left + side * (seen[0] - across.min())
        if across.max() - seen[1] > HIDDEN * wide:
            right = right - side * (across.max() - seen[1])
        # the model puts the chin a little high and the line between face and neck is a little low, so the middle of the two is used
        end = chin
        for step in range(int(.08 * np.linalg.norm(brow - chin)) + 1):
            p = chin - up * step
            i, j = int(p[1] - y0), int(p[0] - x0)
            if not (0 <= i < mask.shape[0] and 0 <= j < mask.shape[1]) or mask[i, j] != 3:
                break
            end = p
        chin = (chin + end) / 2
        brows = (2 * q[[55, 285]].mean(0) + q[[107, 336]].mean(0)) / 3
        faces.append(dict(
            points=dict(hairline=hairline, top=q[10], brows=brows, eyes=(q[33] + q[133] + q[362] + q[263]) / 4, nose=q[94],
                        mouth=(q[13] + q[14]) / 2, chin=chin, left=left, right=right,
                        mouth_l=q[61], mouth_r=q[291], nose_l=q[64], nose_r=q[294], lip_top=q[0], lip_bottom=q[17],
                        eye_lo=q[33], eye_li=q[133], eye_ri=q[362], eye_ro=q[263],
                        brow_lo=q[70], brow_li=q[[55, 107]].mean(0), brow_ri=q[[285, 336]].mean(0), brow_ro=q[300]),
            turned=turned, width_ok=turned < 25, usable=turned < 50, hairline_ok=ends_in == 1 and not hidden, mask=(mask, x0, y0)))
    return faces


def upwards(face, straight=12):
    """Which way is up on this face. The edges of the picture come first: only a head tilted by more than `straight` degrees gets a tilted rectangle."""
    up = np.subtract(face['points']['brows'], face['points']['chin'])
    tilt = abs(math.degrees(math.atan2(up[0], -up[1])))
    return np.array([0., -1.]) if tilt <= straight else up / np.linalg.norm(up)


def _along(face, name):
    """How far down the face a point is, in pixels from the chin, measured along the face itself."""
    p = face['points']
    return float(np.dot(p[name] - p['chin'], upwards(face)))


def face_proportions(face):
    """The fixed list of face proportions. Only those that can be seen in this picture are returned."""
    y = {k: _along(face, k) for k in ('hairline', 'brows', 'eyes', 'nose', 'mouth')}
    p, out = face['points'], {}
    if not face['usable']:
        return out
    if face['hairline_ok']:
        if face['width_ok']:
            out['face height : face width'] = y['hairline'] / face_sizes(face)['face width']
        out['brows to chin : forehead'] = y['brows'] / (y['hairline'] - y['brows'])
        out['whole face : brows to chin'] = y['hairline'] / y['brows']
    out['eyes to chin : eyes to mouth'] = y['eyes'] / (y['eyes'] - y['mouth'])
    out['eyes to mouth : mouth to chin'] = (y['eyes'] - y['mouth']) / y['mouth']
    out['nose to chin : mouth to chin'] = y['nose'] / y['mouth']
    if face['width_ok']:
        out['mouth width : nose width'] = np.linalg.norm(p['mouth_l'] - p['mouth_r']) / np.linalg.norm(p['nose_l'] - p['nose_r'])
    return out


WIDTHS = 'face width', 'both eyes', 'between the eyes', 'one eye', 'eyebrow', 'nose width', 'mouth width'
HEIGHTS = 'face height', 'forehead', 'brows to nose', 'eyes to mouth', 'nose to chin', 'mouth to chin', 'lips'


def face_box(face):
    """The margins of a face: cheek to cheek, and chin to hairline. Returns the four corners."""
    p, up = face['points'], upwards(face)
    side = np.array([-up[1], up[0]])
    x = [float(np.dot(p[k] - p['chin'], side)) for k in ('left', 'right')]
    top = float(np.dot(p['hairline' if face['hairline_ok'] else 'top'] - p['chin'], up))
    return [p['chin'] + side * a + up * b for a, b in ((min(x), top), (max(x), top), (max(x), 0), (min(x), 0))]


def face_sizes(face):
    """How big everything on a face is and how far apart, in pixels. Sizes that can't be seen in this picture are left out."""
    if not face['usable']:
        return {}
    p, box = face['points'], face_box(face)
    y = {k: _along(face, k) for k in ('hairline', 'brows', 'eyes', 'nose', 'mouth')}
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    out = {}
    if face['width_ok']:
        out.update({'face width': float(np.linalg.norm(box[1] - box[0])), 'both eyes': d('eye_lo', 'eye_ro'), 'between the eyes': d('eye_li', 'eye_ri'),
                    'one eye': (d('eye_lo', 'eye_li') + d('eye_ri', 'eye_ro')) / 2, 'eyebrow': (d('brow_lo', 'brow_li') + d('brow_ri', 'brow_ro')) / 2,
                    'nose width': d('nose_l', 'nose_r'), 'mouth width': d('mouth_l', 'mouth_r')})
    if face['hairline_ok']:
        out.update({'face height': y['hairline'], 'forehead': y['hairline'] - y['brows']})
    out.update({'brows to nose': y['brows'] - y['nose'], 'eyes to mouth': y['eyes'] - y['mouth'], 'nose to chin': y['nose'], 'mouth to chin': y['mouth'], 'lips': d('lip_top', 'lip_bottom')})
    return out


def every_pair(sizes):
    """Every size against every other one, the bigger divided by the smaller."""
    names = [n for n in WIDTHS + HEIGHTS if n in sizes]
    return {(a, b): max(sizes[a], sizes[b]) / min(sizes[a], sizes[b]) for i, a in enumerate(names) for b in names[i + 1:]}


# --- bodies -----------------------------------------------------------------------------------------
JOINTS = {'shoulder': (11, 12), 'elbow': (13, 14), 'wrist': (15, 16), 'hip': (23, 24), 'knee': (25, 26), 'ankle': (27, 28),
          'heel': (29, 30), 'toe': (31, 32)}


def find_bodies(img, sure=.5):
    """Bodies with named joints; only joints the model is sure about. Fingertips come from the hand model."""
    h, w = img.shape[:2]
    bodies = []
    for lms in _model('pose').detect(_mp(img)).pose_landmarks:
        pts = {}
        for name, pair in JOINTS.items():
            for side, i in zip(('left', 'right'), pair):
                if lms[i].visibility >= sure and 0 <= lms[i].x <= 1 and 0 <= lms[i].y <= 1:
                    pts[f'{side} {name}'] = np.array([lms[i].x * w, lms[i].y * h])
        for side in ('left', 'right'):
            if f'{side} wrist' in pts and f'{side} elbow' in pts:
                wr = pts[f'{side} wrist']
                s = int(np.linalg.norm(wr - pts[f'{side} elbow']) * 1.3)
                x0, y0 = np.maximum(0, (wr - s).astype(int))
                crop = img[y0:y0 + 2 * s, x0:x0 + 2 * s]
                if min(crop.shape[:2]) < 20:
                    continue
                forearm, best = np.linalg.norm(wr - pts[f'{side} elbow']), None
                for turn in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):  # hands hang, point, rest
                    c = crop if turn is None else cv2.rotate(crop, turn)
                    k = 700 / max(c.shape)
                    res = _model('hand').detect(_mp(cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)))
                    if not res.hand_landmarks:
                        continue
                    q = np.array([(p.x * c.shape[1], p.y * c.shape[0]) for p in res.hand_landmarks[0]])
                    ch, cw = crop.shape[:2]
                    if turn == cv2.ROTATE_90_CLOCKWISE:
                        q = np.column_stack([q[:, 1], ch - q[:, 0]])
                    elif turn == cv2.ROTATE_90_COUNTERCLOCKWISE:
                        q = np.column_stack([cw - q[:, 1], q[:, 0]])
                    elif turn == cv2.ROTATE_180:
                        q = np.column_stack([cw - q[:, 0], ch - q[:, 1]])
                    q = q + (x0, y0)
                    miss = np.linalg.norm(q[0] - wr) / forearm        # the hand has to start where the arm ends
                    length = sum(np.linalg.norm(q[a] - q[b]) for a, b in ((0, 9), (9, 10), (10, 11), (11, 12)))
                    sure_ = res.handedness[0][0].score
                    if miss < .35 and 1 <= forearm / length <= 2.4 and (best is None or sure_ > best[0]):
                        best = sure_, q
                if best:
                    for n, i in (('wrist', 0), ('palm', 9), ('knuckle', 10), ('fingertip', 12)):
                        pts[f'{side} {n}'] = best[1][i]
            # a foot pointing at you looks short, so only feet seen from the side count
            leg = [pts.get(f'{side} {n}') for n in ('knee', 'ankle', 'heel', 'toe')]
            if all(v is not None for v in leg):
                if not 1 <= np.linalg.norm(leg[0] - leg[1]) / max(1, np.linalg.norm(leg[2] - leg[3])) <= 2.4:
                    del pts[f'{side} heel'], pts[f'{side} toe']
            else:
                pts.pop(f'{side} heel', None), pts.pop(f'{side} toe', None)
        # the model sometimes finds the same person twice
        same = any(len(k := pts.keys() & o.keys()) and np.mean([np.linalg.norm(pts[n] - o[n]) for n in k]) < .05 * max(h, w) for o in bodies)
        if not same:
            bodies.append(pts)
    return bodies


def chain(p, side, limb):
    """The Fibonacci chain of a limb, from the end inwards: hand, forearm, both together, whole arm (or foot, shin, both, leg)."""
    names = (('wrist', 'fingertip'), 'elbow', 'shoulder') if limb == 'arm' else (('heel', 'toe'), 'knee', 'hip')
    joint = 'wrist' if limb == 'arm' else 'ankle'
    need = [f'{side} {n}' for n in (*names[0], names[1], names[2], joint)]
    if not all(n in p for n in need):
        return None
    d = lambda a, b: float(np.linalg.norm(np.subtract(p[f'{side} {a}'], p[f'{side} {b}'])))
    if limb == 'arm' and f'{side} palm' in p:
        end = d('wrist', 'palm') + d('palm', 'knuckle') + d('knuckle', 'fingertip')
    else:
        end = d(*names[0])
    mid = d(names[1], joint)
    return end, mid, end + mid, end + mid + d(names[2], names[1])


def body_proportions(p):
    """The fixed list of body proportions, for joints from the model or marked by hand."""
    out = {}

    def d(*names):  # length along a chain of joints, so a bent arm is still measured correctly
        return sum(np.linalg.norm(np.subtract(p[a], p[b])) for a, b in zip(names, names[1:])) if all(n in p for n in names) else None

    def add(name, a, b):
        if a and b:
            out[name] = a / b
    for s in ('left', 'right'):
        c = chain(p, s, 'arm')
        if c:
            add(f'{s} forearm : hand', c[1], c[0])
            add(f'{s} forearm with hand : forearm', c[2], c[1])
            add(f'{s} arm : forearm with hand', c[3], c[2])
        c = chain(p, s, 'leg')
        if c:
            add(f'{s} shin : foot', c[1], c[0])
            add(f'{s} leg : shin with foot', c[3], c[2])
        add(f'{s} thigh : shin', d(f'{s} hip', f'{s} knee'), d(f'{s} knee', f'{s} ankle'))
    if {'crown', 'navel', 'sole'} <= p.keys():
        y = {n: p[n][1] for n in ('crown', 'navel', 'sole')}        # heights only, for figures that stand
        long, short = sorted((y['sole'] - y['navel'], y['navel'] - y['crown']), reverse=True)
        add('height : longer part, cut at the navel', long + short, long)
        add('longer : shorter part, cut at the navel', long, short)
    if {'shoulders', 'groin', 'crown', 'chin'} <= p.keys():
        add('torso : head', d('shoulders', 'groin'), d('crown', 'chin'))
    if {'shoulders', 'groin', 'right shoulder', 'right fingertip'} <= p.keys():
        add('arm : torso', d('right shoulder', 'right elbow', 'right wrist', 'right fingertip'), d('shoulders', 'groin'))
    return out


def hand_marks(name):
    """Points marked by hand, for pictures the models cannot read. In pixels of the original picture."""
    return json.loads((ROOT / 'notebooks' / 'marks.json').read_text(encoding='utf8')).get(name)


# --- verdicts and pictures --------------------------------------------------------------------------
def verdict(r):
    off = abs(r / PHI - 1)
    return 'golden' if off <= GOLDEN else 'close' if off <= CLOSE else 'no'


def draw_face(img, face, ax, title='', lines=True, labels=True):
    """The margins of a face in yellow. Blue lines are the widths, and the ruler on the right shows the heights."""
    box, p = face_box(face), face['points']
    right, down = box[1] - box[0], box[3] - box[0]
    W, H = np.linalg.norm(right), np.linalg.norm(down)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def line(a, b, **k):
        ax.plot([a[0], b[0]], [a[1], b[1]], **k)
    if lines:
        for i, (a, b) in enumerate(zip(box, box[1:] + box[:1])):
            line(a, b, color=GOLD, lw=3, ls='--' if i == 0 and not face['hairline_ok'] else '-')     # dashed: the hairline is hidden
        if face['width_ok']:
            for a, b in (('brow_lo', 'brow_li'), ('brow_ri', 'brow_ro'), ('eye_lo', 'eye_li'), ('eye_ri', 'eye_ro'), ('nose_l', 'nose_r'), ('mouth_l', 'mouth_r')):
                line(p[a], p[b], color='white', lw=4.5); line(p[a], p[b], color=BLUE, lw=2.5)
        marks = [('hairline' if face['hairline_ok'] else 'top', 1.)] + [(k, _along(face, k) / H) for k in ('brows', 'nose', 'mouth')] + [('chin', 0.)]
        at = lambda share, out=.07: box[2] - down * share + right * out
        line(at(1), at(0), color=RED, lw=2.5)
        for (a, top), (b, low) in zip(marks, marks[1:]):
            line(at(top, .04), at(top, .1), color=RED, lw=2.5); line(at(low, .04), at(low, .1), color=RED, lw=2.5)
            if labels and face['hairline_ok']:
                ax.text(*at((top + low) / 2, .13), f'{(top - low) * 100:.0f}%', color=RED, fontsize=11, fontweight='bold', va='center',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
    if lines and face['hairline_ok'] and face['width_ok']:
        title = f'{title}\nheight : width = {H / W:.2f}'
    m = H * .3
    xs, ys = [c[0] for c in box], [c[1] for c in box]
    ax.set_xlim(max(0, min(xs) - m), min(img.shape[1], max(xs) + m * 1.3))
    ax.set_ylim(min(img.shape[0], max(ys) + m), max(0, min(ys) - m))
    ax.set_title(title, fontsize=11)
    ax.axis('off')


def draw_body(img, p, ax, title=''):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for s in ('left', 'right'):
        for joints in (('shoulder', 'elbow', 'wrist', 'fingertip'), ('hip', 'knee', 'ankle'), (None, None, 'heel', 'toe')):
            for (a, b), col in zip(zip(joints, joints[1:]), (BLUE, GOLD, RED)):
                a, b = p.get(f'{s} {a}'), p.get(f'{s} {b}')
                if a is not None and b is not None:
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=4, marker='o', ms=6, mec='white')
    if 'navel' in p:
        x = p['crown'][0]
        ax.plot([x, x], [p['crown'][1], p['navel'][1]], color=RED, lw=4, marker='_', ms=14)
        ax.plot([x, x], [p['navel'][1], p['sole'][1]], color=GOLD, lw=4, marker='_', ms=14)
    ax.set_title(title, fontsize=11)
    ax.axis('off')


# --- rectangles: windows, doors, frames, facades ----------------------------------------------------
def _snap(g, q):
    """Width and height of a four-cornered shape, with every side moved to where the brightness changes most."""
    q = q.astype(np.float32)
    s, d = q.sum(1), q[:, 0] - q[:, 1]
    q = q[[s.argmin(), d.argmax(), s.argmax(), d.argmin()]]          # top left, top right, bottom right, bottom left
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    m, z = 7, 4                                                      # look 7 pixels to both sides, in quarter pixels
    to = np.float32([[m, m], [m + w, m], [m + w, m + h], [m, m + h]]) * z
    p = cv2.warpPerspective(g, cv2.getPerspectiveTransform(q, to), (int((w + 2 * m) * z), int((h + 2 * m) * z)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = cv2.GaussianBlur(p, (0, 0), 3).astype(float)
    a, b = p.shape
    across, down = np.abs(np.diff(p[a // 4:3 * a // 4].mean(0))), np.abs(np.diff(p[:, b // 4:3 * b // 4].mean(1)))
    k = 2 * m * z
    side = lambda v: (len(v) - k + v[-k:].argmax() - v[:k].argmax()) / z
    return side(across), side(down)


def find_rectangles(img, smallest=.0008):
    """Four-cornered shapes seen from the front, as (width, height, corners)."""
    # windows can be darker, lighter or just outlined, so several black-and-white versions are searched
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    views = [cv2.dilate(cv2.Canny(g, lo, lo * 3), np.ones((3, 3))) for lo in (20, 40, 70)]
    views += [cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, kind, size, 8)
              for size in (31, 91) for kind in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV)]
    found = []
    for c in (c for e in views for c in cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]):
        q = cv2.approxPolyDP(c, .02 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q) or cv2.contourArea(q) < smallest * img.shape[0] * img.shape[1]:
            continue
        (cx, cy), (a, b), ang = cv2.minAreaRect(q)
        if cv2.contourArea(q) < .93 * a * b or a * b > .5 * img.shape[0] * img.shape[1]:  # crooked, or the picture's own edge
            continue
        if max(a, b) > 4 * min(a, b):  # pilasters and beams, not windows
            continue
        # the same window found again, often with a halo around it
        if not any(math.hypot(cx - o[3][0], cy - o[3][1]) < max(8, .12 * min(a, b)) and .45 < a * b / (o[0] * o[1]) < 2.2 for o in found):
            found.append((*(_snap(g, q.reshape(4, 2)) if min(a, b) > 20 else (a, b)), q.reshape(4, 2), (cx, cy)))
    return [(a, b, q) for a, b, q, _ in found]


def golden_sequence(ax, x, y, w, steps=5, color=RED, lw=3):
    """A golden rectangle of width w with squares taken off it one after another, and the spiral through them."""
    h = w / PHI
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=color, lw=lw))
    for i in range(steps):   # squares go right, bottom, left, top, right...
        side = i % 4
        s = min(w, h)
        # each quarter circle starts where the last one ended, around the corner next to the squares still to come
        if side == 0:
            sx, sy = x + w - s, y
            c, a = (sx, sy), (0, 90)
        elif side == 1:
            sx, sy = x, y + h - s
            c, a = (sx + s, sy), (90, 180)
        elif side == 2:
            sx, sy = x, y
            c, a = (sx + s, sy + s), (180, 270)
        else:
            sx, sy = x + w - s, y
            c, a = (sx, sy + s), (270, 360)
        ax.add_patch(plt.Rectangle((sx, sy), s, s, fill=False, ec=color, lw=lw * .7))
        if side == 0:
            w -= s
        elif side == 1:
            h -= s
        elif side == 2:
            x += s; w -= s
        else:
            y += s; h -= s
        t = np.radians(np.linspace(*a, 40))
        ax.plot(c[0] + s * np.cos(t), c[1] + s * np.sin(t), color=GOLD, lw=lw)
