"""Counts spirals in plants and measures how fast natural spirals grow. Neither part is told about Fibonacci or phi."""
import json

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize

from phispy_draw import GOLD, nice, read_json, rgb
from phispy_parts import PHI, ROOT

cv2.setNumThreads(1)
TURN, DEPTH = 720, 160                       # size of an unwrapped picture: once around, and from inside to outside


def unwrap(gray, centre, r0, r1, squash=1., tilt=0.):
    """The ring between r0 and r1 as a rectangle: angle across, log of the distance down. Spirals become slanted lines.
    `squash` and `tilt` undo a head that is seen a little from the side."""
    a = np.linspace(0, 2 * np.pi, TURN, endpoint=False)
    r = np.geomspace(r0, r1, DEPTH)[:, None]
    u, v = r * np.cos(a), r * np.sin(a) * squash
    x, y = centre[0] + u * np.cos(tilt) - v * np.sin(tilt), centre[1] + u * np.sin(tilt) + v * np.cos(tilt)
    return cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def spectrum(strip):
    """How strong n spiral arms are, for each n and slant."""
    g = strip.astype(float)
    g = (g - cv2.GaussianBlur(g, (0, 0), 30)) / (np.sqrt(cv2.GaussianBlur((g - g.mean()) ** 2, (0, 0), 40)) + 6)
    g = (g - g.mean(1, keepdims=True)) * np.hanning(DEPTH)[:, None]
    return np.abs(np.fft.fft2(g, (DEPTH * 2, TURN)))[:, :200]


def count(gray, centre, r0, r1, low=4, high=160, refine=True):
    """Number of spirals turning each way: the strongest stripes that slant left and right."""
    def peaks(p):
        F = spectrum(unwrap(gray, p[:2], r0, r1, p[2], p[3]))
        quiet = np.median(F, 0)                # few arms are always louder than many, so each count is compared with its own noise
        F = F / np.convolve(np.pad(quiet, 3, 'edge'), np.ones(7) / 7, 'valid')
        n = F.shape[0] // 2
        one, two = F[3:n, low:high], F[n:-3, low:high]
        return [(int(h.max(0).argmax()) + low, float(h.max()), h.max(0)) for h in (one, two)]
    p = np.array([*centre, 1., 0.], float)
    if refine:                                 # the sharpest stripes tell where the centre is
        cost = lambda q: -sum(k[1] for k in peaks((q[0] * r0 * .3 + centre[0], q[1] * r0 * .3 + centre[1], 1 - abs(q[2]) * .1, q[3])))
        best = min((minimize(cost, (0, 0, s, t), method='Nelder-Mead', options=dict(maxiter=60, initial_simplex=np.array([(0, 0, s, t), (.5, 0, s, t), (0, .5, s, t), (0, 0, s + 1, t), (0, 0, s, t + .7)]))) for s, t in ((0, 0), (1.5, 0), (1.5, 1.57))), key=lambda m: m.fun).x
        p = np.array([best[0] * r0 * .3 + centre[0], best[1] * r0 * .3 + centre[1], 1 - abs(best[2]) * .1, best[3]])
    return p, peaks(p)


def grow(points, centre=None):
    """Fits r = a·exp(b·angle) to points marked along a spiral, from the inside out.
    Finds the centre by itself, unless it is given.
    Returns the centre, a, b, the angles and the typical error. `np.exp(b * pi / 2)` is the growth per quarter turn."""
    p = np.array(points, float)
    size = np.ptp(p, 0).max()

    def polar(c):
        d = p - np.array(c) * size - p.mean(0)
        return np.log(np.hypot(*d.T)), np.unwrap(np.arctan2(d[:, 1], d[:, 0]))

    def off(c):
        r, a = polar(c)
        return r - np.polyval(np.polyfit(a, r, 1), a)
    best = min((least_squares(off, (x, y), loss='soft_l1', f_scale=.05, bounds=(-.6, .6)) for x in (-.15, 0, .15) for y in (-.15, 0, .15)),
               key=lambda m: m.cost - .02 * abs(np.ptp(polar(m.x)[1])))
    best = best.x if centre is None else (np.array(centre) - p.mean(0)) / size
    r, a = polar(best)
    b, log_a = np.polyfit(a, r, 1)
    if b * (a[-1] - a[0]) < 0:
        b, log_a = -b, log_a
    return dict(centre=best * size + p.mean(0), a=np.exp(log_a), b=b, angles=a, error=float(np.median(np.abs(off(best)))))


def quarter(fit):
    """How many times wider the spiral gets with every quarter turn. A golden spiral: 1.618."""
    return float(np.exp(abs(fit['b']) * np.pi / 2))


def spiral(fit, growth=None, more=0.):
    """The fitted spiral as a line, or one with another growth that ends in the same place."""
    a = np.linspace(fit['angles'][0], fit['angles'][-1], 600)
    r = fit['a'] * np.exp(fit['b'] * a)
    if growth:
        r = r[-1] * growth ** (-np.abs(a - a[-1]) / (np.pi / 2))
    return fit['centre'][0] + r * np.cos(a), fit['centre'][1] + r * np.sin(a)


CROP = {'Veiled_chameleon': ((20, 420), (720, 400)), 'Sundial_shell': ((610, 1280), (1084, 430))}      # only the part with the spiral


# --- drawing --------------------------------------------------------------------------------------------
def arms(gray, seen, r0, r1, n, way):
    """The n spiral lines that the count is based on, as lines on the picture."""
    F = np.fft.fft2((lambda g: (g - g.mean(1, keepdims=True)) * np.hanning(DEPTH)[:, None])(unwrap(gray, seen[:2], r0, r1, seen[2], seen[3]).astype(float)), (DEPTH * 2, TURN))
    rows = np.arange(3, DEPTH) if way == 0 else np.arange(DEPTH, 2 * DEPTH - 3)
    k = rows[np.abs(F[rows, n]).argmax()]
    slant, phase, d = (k if k < DEPTH else k - 2 * DEPTH), np.angle(F[k, n]), np.arange(DEPTH)
    r = r0 * (r1 / r0) ** (d / (DEPTH - 1))
    for m in range(n):
        a = (2 * np.pi * m - phase - np.pi * slant * d / DEPTH) / n
        u, v = r * np.cos(a), r * np.sin(a) * seen[2]
        yield seen[0] + u * np.cos(seen[3]) - v * np.sin(seen[3]), seen[1] + u * np.sin(seen[3]) + v * np.cos(seen[3])


def picture(name):
    return cv2.imread(str(ROOT / 'images' / 'nature' / f'{name}.jpg'))


def gray(name):
    return cv2.createCLAHE(3, (8, 8)).apply(cv2.cvtColor(picture(name), cv2.COLOR_BGR2GRAY))


def draw_arms(ax, name, ring):
    """Both families of spirals that were counted in one ring of a plant."""
    c = read_json('nature.json')[name][ring]
    ax.imshow(rgb(picture(name), .25)); ax.axis('off')
    for way, colour in ((0, '#0077c8'), (1, '#d81b60')):
        for i, (x, y) in enumerate(arms(gray(name), c['seen'], c['r0'], c['r1'], c['counts'][way], way)):
            ax.plot(x, y, color='white', lw=5); ax.plot(x, y, color=colour, lw=2.6, label=f"{c['counts'][way]} spirals" if not i else None)
    x, y, r = c['seen'][0], c['seen'][1], c['r1'] * 1.25
    ax.set(xlim=(x - r, x + r), ylim=(y + r, y - r)); ax.legend(loc='upper right', fontsize=13, framealpha=.95); ax.set_title(nice(name))


def draw_growth(ax, name, marks):
    """The spiral that fits the marked points, and the golden spiral that ends in the same place. Returns growth per quarter turn."""
    f = grow(marks['points'], marks.get('centre')); q = quarter(f)
    ax.imshow(rgb(picture(name), .3)); ax.axis('off')
    for line, colour, style in ((spiral(f), '#0077c8', '-'), (spiral(f, PHI), GOLD, '--')):
        ax.plot(*line, color='white', lw=6); ax.plot(*line, style, color=colour, lw=3)
    if name in CROP:
        ax.set(xlim=CROP[name][0], ylim=CROP[name][1])
    ax.set_title(f'{nice(name)}: × {q:.2f} every quarter turn')
    return q


if __name__ == '__main__':                     # python notebooks/phispy_nature.py : counts the spirals, about two minutes
    out = {}
    for name, h in read_json('nature_marks.json')['heads'].items():
        out[name] = []
        for a, b in h['rings']:
            r0, r1 = a * h['radius'], b * h['radius']
            seen, found = count(gray(name), h['centre'], r0, r1)
            out[name].append(dict(r0=r0, r1=r1, seen=seen.tolist(), counts=[f[0] for f in found]))
            print(name, a, b, out[name][-1]['counts'], flush=True)
    (ROOT / 'notebooks' / 'nature.json').write_text(json.dumps(out, indent=1), encoding='utf8')
