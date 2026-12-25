"""Everything the notebook draws. The measuring is done in phispy_eye.py, phispy_buildings.py and phispy_parts.py."""
import functools
import json
import os
import threading

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.figure import Figure

import phispy_buildings as B
import phispy_eye as E
import phispy_parts as P
from phispy_parts import PHI, ROOT

WINE, ROSE, GOLD, BLUE, INK = '#a8324a', '#e6c3cb', '#e0a100', '#2a78d6', '#1e1719'
STEP = {1: '#e0a100', 2: '#d81b60', 3: '#0077c8', 4: '#1a9850', 5: '#6a3d9a'}    # colour of a sequence by its number of steps
NAMES = {'Persian_Mosque': 'Sheikh Lotfollah Mosque', 'Da_Vinci': 'Vitruvian Man', 'Demoiselles_dAvignon': "Les Demoiselles d'Avignon", 'St_Basils_Cathedral': "St Basil's Cathedral",
         'Bridge_over_a_Pond_of_Water_Lilies': 'Bridge over a Pond of Water Lilies', 'Ordinary_01': 'House in London'}
# left out of the notebook on GitHub, because the pictures have no licence I know of
HIDDEN = {'A_Stroll_in_Xizhou', 'Demoiselles_dAvignon'} if os.environ.get('PHISPY_PUBLIC') else set()
plt.rcParams.update({'figure.dpi': 80, 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})


def one_at_a_time(cls, name, lock=threading.RLock()):
    """Jupyter may run sliders in a second thread. If both threads render the same chart, parts of it go missing, so they take turns."""
    draw = getattr(cls, name)

    @functools.wraps(draw)
    def wait(*args, **kwargs):
        with lock:
            return draw(*args, **kwargs)
    setattr(cls, name, wait)


one_at_a_time(FigureCanvasBase, 'print_figure')
one_at_a_time(Figure, 'tight_layout')


def only_cells_show_charts():
    """After every slider message Jupyter redraws, shows and closes all open charts, even ones a cell is still drawing. Now only cells can."""
    try:
        from IPython import get_ipython
    except ImportError:
        return
    shell = get_ipython()
    if shell is None or hasattr(shell.events.trigger, 'only_cells'):
        return
    trigger = shell.events.trigger

    def careful(event, *args, **kwargs):
        if event != 'post_execute' or threading.current_thread() is threading.main_thread():
            trigger(event, *args, **kwargs)
    careful.only_cells = True
    shell.events.trigger = careful


only_cells_show_charts()


def nice(name):
    name = getattr(name, 'stem', name)
    if name[:3].isdigit():
        return f"{name[4:].replace('_', ' ')} (no. {int(name[:3])})"
    return NAMES.get(name, name).replace('_', ' ')


def pictures(folder):
    return sorted(f for f in (ROOT / 'images' / folder).glob('*') if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp') and f.stem not in HIDDEN)


def read_json(name):
    out = json.loads((ROOT / 'notebooks' / name).read_text(encoding='utf8'))
    return {k: v for k, v in out.items() if k not in HIDDEN} if isinstance(out, dict) else out


def alone(width, height):
    """A figure for sliders. It stays out of pyplot, so a moving slider can't disturb a chart that is being drawn."""
    fig = Figure(figsize=(width, height), dpi=80)
    return fig, fig.add_subplot()


def measured(ax, img, points, size=1., room=.35, lines=True):
    """A face with the three heights that make up one proportion."""
    ys = [float(p[1]) for p in points]; x = float(np.mean([p[0] for p in points])); h = ys[2] - ys[0]
    ax.imshow(rgb(img)); ax.axis('off')
    for y in ys if lines else ():
        ax.plot([x - .62 * h, x + .62 * h], [y, y], color='white', lw=4); ax.plot([x - .62 * h, x + .62 * h], [y, y], color=WINE, lw=2)
    m = (ys[0] + ys[2]) / 2 - room * h
    ax.set(xlim=(x - 1.15 * h * size, x + 1.15 * h * size), ylim=(m + 1.45 * h * size, m - 1.45 * h * size))


def shares(faces):
    """Where everything is on a face: every width as a share of the face width, every height as a share of the face height."""
    full = [f for f in faces if len(f) == len(P.WIDTHS + P.HEIGHTS)]
    row = lambda n, whole: dict(part=n, measured_against=whole, share=f'{np.mean([f[n] / f[whole] for f in full]):.0%}', from_to=' to '.join(f'{np.percentile([f[n] / f[whole] for f in full], c):.0%}' for c in (5, 95)))
    return pd.DataFrame([row(n, P.WIDTHS[0]) for n in P.WIDTHS[1:]] + [row(n, P.HEIGHTS[0]) for n in P.HEIGHTS[1:]])


def pair_matrix(ax, faces, title):
    """Everything on a face against everything else. The number is the typical ratio, bigger : smaller."""
    names, pairs = P.WIDTHS + P.HEIGHTS, [P.every_pair(f) for f in faces]
    for j, a in enumerate(names):
        for i, b in enumerate(names[j + 1:], j + 1):
            v = [p[a, b] for p in pairs if (a, b) in p]
            if v:
                r = float(np.median(v)); off = abs(r / PHI - 1)
                colour = WINE if off <= P.GOLDEN else ROSE if off <= P.CLOSE else '#f7f3f1'
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=colour, ec='white', lw=2))
                ax.text(j, i, f'{r:.2f}', ha='center', va='center', fontsize=10, color='white' if colour == WINE else '#1e1719', fontweight='bold' if off <= P.CLOSE else None)
    ax.set(xlim=(-.5, len(names) - 1.5), ylim=(len(names) - .5, .5), title=title)
    ax.set_xticks(range(len(names) - 1), names[:-1], rotation=40, ha='right'); ax.set_yticks(range(1, len(names)), names[1:])
    ax.tick_params(length=0); ax.spines[:].set_visible(False)


def switch(draw, label='Show the lines'):
    """The same picture with and without lines, and a box to tick. Works without running the notebook."""
    import base64, io, uuid
    from IPython.display import HTML
    name, tags, frame = 'phi' + uuid.uuid4().hex[:8], [], None
    for kind, lines in (('with', True), ('without', False)):
        fig, out = draw(lines), io.BytesIO()
        frame = frame or fig.get_tightbbox(fig.canvas.get_renderer()).padded(.1)       # both pictures get the same frame, so nothing jumps
        fig.savefig(out, format='jpeg', dpi=80, bbox_inches=frame, pil_kwargs=dict(quality=88)); plt.close(fig)
        tags.append(f'<img class="{kind}" style="max-width:100%" src="data:image/jpeg;base64,{base64.b64encode(out.getvalue()).decode()}">')
    return HTML(f'<style>#{name}:checked ~ .without, #{name}:not(:checked) ~ .with {{display:none}}</style><div><input type="checkbox" id="{name}" checked style="width:18px;height:18px;vertical-align:middle">'
                f'<label for="{name}" style="font-size:16px;margin-left:8px">{label}</label><br>{"".join(tags)}</div>')


def straight(name):
    return cv2.imread(str(ROOT / 'images' / 'straightened' / f'{name}.jpg'))


def rgb(img, fade=0.):
    return (img[:, :, ::-1] * (1 - fade) + 255 * fade).astype(np.uint8)


def canvas(count, columns, width=19, height=5.):
    rows = -(-count // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(width, height * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    return fig, axes.ravel()


# --- golden sequences ---------------------------------------------------------------------------------
def squares(box, cuts):
    """The square taken off at every cut, with the corner its quarter circle turns around, and what is left at the end."""
    x0, y0, x1, y1 = box
    against = {'left': 'right', 'right': 'left', 'top': 'bottom', 'bottom': 'top'}
    turn = {'right': 'bottom', 'bottom': 'left', 'left': 'top', 'top': 'right'}
    out = []
    for i, (side, at) in enumerate(cuts):
        square = {'right': (at, y0, x1, y1), 'left': (x0, y0, at, y1), 'bottom': (x0, at, x1, y1), 'top': (x0, y0, x1, at)}[side]
        x0, y0, x1, y1 = {'right': (x0, y0, at, y1), 'left': (at, y0, x1, y1), 'bottom': (x0, y0, x1, at), 'top': (x0, at, x1, y1)}[side]
        after = cuts[i + 1][0] if i + 1 < len(cuts) else turn[side]
        if (after in ('left', 'right')) == (side in ('left', 'right')):
            after = turn[side]
        corner = {against[side], against[after]}
        out.append((square, (square[0] if 'left' in corner else square[2], square[1] if 'top' in corner else square[3]), side))
    return out, (x0, y0, x1, y1)


def arc(square, centre, side, points=40):
    """A quarter circle through a square, from the outside of the spiral inwards."""
    sx = (square[0] if centre[0] == square[2] else square[2]) - centre[0]
    sy = (square[1] if centre[1] == square[3] else square[3]) - centre[1]
    t = np.linspace(0, np.pi / 2, points)
    t = t if side in ('left', 'right') else t[::-1]
    return centre[0] + sx * np.cos(t), centre[1] + sy * np.sin(t)


def perfect(x, y, w, steps, h=None):
    """The cuts of an exact golden rectangle: right, bottom, left, top, and round again."""
    h = h or w / PHI
    box, cuts = (x, y, x + w, y + h), []
    for i in range(steps):
        side = ('right', 'bottom', 'left', 'top')[i % 4]
        if side == 'right':
            w -= h; cuts.append((side, x + w))
        elif side == 'bottom':
            h -= w; cuts.append((side, y + h))
        elif side == 'left':
            x += h; w -= h; cuts.append((side, x))
        else:
            y += w; h -= w; cuts.append((side, y))
    return box, cuts


def frame(ax, box, colour, lw=2.5, fill=0.):
    x0, y0, x1, y1 = box
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc=colour, alpha=fill, lw=0))
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=colour, lw=lw))


def sequence(ax, box, cuts, colour, lw=2.5, spiral=True, fill=.1):
    """A golden rectangle, the squares inside it that the picture really shows, and the spiral through them."""
    frame(ax, box, colour, lw, fill)
    parts, rest = squares(box, cuts)
    for square, centre, side in parts:
        frame(ax, square, colour, lw * .7)
        if spiral:
            ax.plot(*arc(square, centre, side), color='white', lw=lw * 1.5)
            ax.plot(*arc(square, centre, side), color=colour, lw=lw * .8)


# --- buildings ----------------------------------------------------------------------------------------
def building(ax, name, study, tolerance=5, steps=1, fade=.45, title=None, spiral=True):
    """One building with every golden sequence that has at least `steps` steps."""
    found = [r for r in study[name]['found'][str(tolerance)] if r['steps'] >= steps]
    flat = straight(name)
    ax.imshow(rgb(flat, fade)); ax.axis('off')
    for r in sorted(found, key=lambda r: r['steps']):
        sequence(ax, r['box'], r['cuts'], STEP[r['steps']], 1.6 + .5 * r['steps'], spiral)
        if r.get('times', 1) > 1:
            x0, y0, x1, y1 = r['box']
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"×{r['times']}", ha='center', va='center', fontweight='bold', bbox=dict(fc='white', ec='none', pad=1.5))
    ax.set(xlim=(0, flat.shape[1]), ylim=(flat.shape[0], 0))
    points = sum(r['points'] for r in found)
    ax.set_title(title or f'{nice(name)}\n{len(found)} golden, {points} points', fontsize=12)
    return found


def repeats_once(study):
    """The same buildings, with every repeated pattern counted once."""
    import phispy_repeats as R
    return {n: dict(b, found={t: R.once(f) for t, f in b['found'].items()}) for n, b in study.items()}


def gallery(names, study, columns=3, height=5.2, **k):
    fig, axes = canvas(len(names), columns, height=height)
    for ax, name in zip(axes, names):
        building(ax, name, study, **k)
    plt.tight_layout(); plt.show()


def first_two(study, names=None, tolerance=5):
    """Every golden rectangle that a real edge cuts into a square and a smaller golden rectangle. Overlapping ones count once."""
    out = []
    for name in names or study:
        kept = []
        for r in sorted((r for r in study[name]['found'][str(tolerance)] if r['steps'] > 1), key=lambda r: -np.prod(np.subtract(r['box'][2:], r['box'][:2]))):
            if not kept or E.iou(r['box'], [k['box'] for k in kept]).max() < .3:
                kept.append(r)
        out += [(name, k) for k in kept]
    return out


def close_up(ax, name, r, margin=.25):
    """One of them from up close: the big rectangle, and the line that cuts off the smaller one."""
    x0, y0, x1, y1 = r['box']
    m = margin * max(x1 - x0, y1 - y0)
    ax.imshow(rgb(straight(name), .15)); ax.axis('off')
    side, p = r['cuts'][0]
    line = ([p, p], [y0, y1]) if side in ('left', 'right') else ([x0, x1], [p, p])
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='white', lw=6)); ax.plot(*line, color='white', lw=6)
    ax.plot(*line, color=GOLD, lw=3.2); ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=WINE, lw=3.2))
    ax.set(xlim=(x0 - m, x1 + m), ylim=(y1 + m, y0 - m)); ax.set_title(nice(name), fontsize=10)


def controls(draw, **widgets):
    """Sliders that redraw one picture. ipywidgets.interactive would also draw and close the unfinished charts of other cells."""
    import ipywidgets as w
    from IPython.display import clear_output
    out = w.Output()

    def again(_=None):
        with out:
            clear_output(wait=True)
            draw(**{k: v.value for k, v in widgets.items()})
    for v in widgets.values():
        v.observe(again, 'value')
    again()
    return w.VBox([*widgets.values(), out])


def step_key():
    fig, ax = plt.subplots(figsize=(13, .5)); ax.axis('off')
    for i, c in STEP.items():
        ax.text(i - 1, .5, f'  {i} step{"s" * (i > 1)}: {E.POINTS[i]} point{"s" * (E.POINTS[i] > 1)}  ', color='white', fontweight='bold', ha='center', va='center', bbox=dict(fc=c, ec='none', pad=6))
    ax.set(xlim=(-.6, 4.6), ylim=(0, 1)); plt.show()


def explorer(study):
    """Sliders: pick a building, how strict to be, and how long a sequence has to be."""
    import ipywidgets as w

    single = repeats_once(study)

    def show(name, tolerance, steps, once):
        from IPython.display import display
        fig, ax = alone(13, 9); found = building(ax, name, single if once else study, tolerance, steps); display(fig)
        print('Sequences by number of steps:', {i: sum(r['steps'] == i for r in found) for i in range(1, 6)})
    return controls(show, name=w.Dropdown(options=[(nice(n), n) for n in study], description='Building'),
                         tolerance=w.IntSlider(5, 1, 10, description='Within, %', continuous_update=False),
                         steps=w.IntSlider(1, 1, 5, description='Min. steps', continuous_update=False),
                         once=w.Checkbox(False, description='Count a repeated pattern once'))


def straightening(names, study):
    fig, axes = plt.subplots(len(names), 4, figsize=(19, 4.4 * len(names)), squeeze=False)
    for row, name in zip(axes, names):
        img, flat, (x0, y0, x1, y1) = cv2.imread(str(ROOT / 'images' / study[name]['file'])), straight(name), B.boxes()[name]
        level, upright = E.contours(flat)
        ink = np.full((*level.shape, 3), 255, np.uint8)
        ink[cv2.dilate(level, np.ones((3, 3))) > 0] = (168, 50, 74)
        ink[cv2.dilate(upright, np.ones((3, 3))) > 0] = (42, 120, 214)
        before, after = study[name]['crooked']
        for ax, pic, t in zip(row, (rgb(img)[y0:y1, x0:x1], rgb(flat), rgb(B.boost(flat)), ink),
                              (f'{nice(name)}: {before:.1f}° off', f'Straightened: {after:.1f}° off', 'Contrast boosted', 'Edges, without texture')):
            ax.imshow(pic); ax.axis('off'); ax.set_title(t, fontsize=12)
    plt.tight_layout(); plt.show()


def spiral_on(name, study, left, right, top, slope=None, steps=8, fade=.6):
    """An exact golden rectangle over a building, as wide as the building, with its squares and spiral."""
    flat = straight(name)
    fig, ax = plt.subplots(figsize=(15, 9.5)); ax.imshow(rgb(flat, fade)); ax.axis('off')
    if slope is not None:
        ax.plot(*slope, '--', color=INK, lw=1.6)
    box, cuts = perfect(left, top, right - left, steps)
    parts, _ = squares(box, cuts)
    frame(ax, box, WINE, 5)
    for square, centre, side in parts:
        frame(ax, square, WINE, 2.6)
    for square, centre, side in parts:
        ax.plot(*arc(square, centre, side), color='white', lw=9, solid_capstyle='round')
    for square, centre, side in parts:
        ax.plot(*arc(square, centre, side), color='#d98200', lw=5.5, solid_capstyle='round')
    ax.set(xlim=(0, flat.shape[1]), ylim=(max(flat.shape[0], box[3] + 5), min(0, top - 10)))
    plt.show()
    return box


# --- music --------------------------------------------------------------------------------------------
RUNS = (1, 1, 2, 3, 5, 8, 13, 21)
BARS = [('2', '4', 4), ('3', '8', 3), ('5', '8', 5), ('4', '4', 8), ('13', '8', 13), ('4', '4', 8), ('7', '8', 7), ('3', '4', 6)]
TONE = dict(zip(range(8), ('#c98a9a', '#c98a9a', '#c98a9a', '#e07a5f', GOLD, BLUE, WINE, '#5c1530')))


def rhythm_spiral(ax):
    """Fibonacci squares, one for every run of beats, with as many notes along the spiral as the run has beats."""
    w, h, cuts, x, y = 34, 21, [], 0, 0
    for i, n in enumerate(RUNS[::-1][:-1]):
        side = ('left', 'top', 'right', 'bottom')[i % 4]
        if side == 'left':
            x += n; w -= n; cuts.append((side, x))
        elif side == 'top':
            y += n; h -= n; cuts.append((side, y))
        elif side == 'right':
            w -= n; cuts.append((side, x + w))
        else:
            h -= n; cuts.append((side, y + h))
    parts, last = squares((0, 0, 34, 21), cuts)
    side = ('left', 'top', 'right', 'bottom')[len(cuts) % 4]
    parts.append((last, (last[2], last[1]), side))          # the very first beat: its arc has to meet the next one
    for k, (square, centre, side) in enumerate(parts):
        i = 7 - k; n = RUNS[i]
        frame(ax, square, TONE[i], 1.6, .13)
        ax.plot(*arc(square, centre, side), color=TONE[i], lw=2, alpha=.6)
        px, py = arc(square, centre, side, 2 * n + 1)
        ax.scatter(px[1::2], py[1::2], s=95 if n > 3 else 34, color=TONE[i], zorder=3)
        ax.text(centre[0] + (np.mean(square[::2]) - centre[0]) * .75, centre[1] + (np.mean(square[1::2]) - centre[1]) * .75, n, ha='center', va='center', fontsize=9 + 1.5 * n, fontweight='bold', color=TONE[i], alpha=.85)
    ax.set(xlim=(-.3, 34.3), ylim=(21.3, -.3), aspect='equal'); ax.axis('off')
    ax.set_title('The same round as a spiral: one note per beat, one square per run', fontsize=12)


def rhythm_staff(axes):
    """The bars with their real time signatures and a note for every eighth. No melody."""
    beat, ends = 0, np.cumsum(RUNS)
    run = lambda b: int(np.searchsorted(ends, b, 'right'))
    for ax, row in zip(axes, (BARS[:5], BARS[5:])):
        ax.axis('off'); x, at = 1.4, {}
        for k in (.2, .6):
            ax.add_patch(plt.Rectangle((k, -.45), .22, .9, color=INK))
        for top, bottom, n in row:
            for t, y in ((top, .42), (bottom, -.42)):
                ax.text(x + .45, y, t, ha='center', va='center', fontsize=19, fontweight='bold', family='serif')
            x += 1.35; first = x
            for _ in range(n):
                at[beat] = x
                ax.add_patch(plt.matplotlib.patches.Ellipse((x, 0), .62, .42, angle=20, color=TONE[run(beat)]))
                ax.plot([x + .28] * 2, [.05, 1.25], color=INK, lw=1.4); x += .98; beat += 1
            ax.plot([first + .28, x - .7], [1.25] * 2, color=INK, lw=6, solid_capstyle='butt')
            ax.plot([x - .2] * 2, [-.55, .55], color=INK, lw=1.4, ls=':' if len(row) == 3 and beat < 54 else '-'); x += .15
        ax.plot([0, x - .35], [0, 0], color=INK, lw=1.2, zorder=0)
        for i, n in enumerate(RUNS):
            a, b = ends[i] - n, ends[i] - 1
            if a in at:
                ax.plot([at[a] - .3, at[a] - .3, at[b] + .3, at[b] + .3], [-.95, -1.15, -1.15, -.95], color=TONE[i], lw=3)
                ax.text((at[a] + at[b]) / 2, -1.75, n, ha='center', va='center', fontsize=22, fontweight='bold', color=TONE[i])
        ax.set(xlim=(0, 41.5), ylim=(-2.2, 1.6))


def rhythm_sound(rounds=2, per_minute=270, rate=22050):
    """The bare rhythm on two drums made here: a low one starts every run, a light one keeps the eighths."""
    from IPython.display import Audio
    step = 60 / per_minute
    out, rng = np.zeros(int(rate * (54 * rounds * step + 1))), np.random.default_rng(0)
    t = np.arange(int(rate * .35)) / rate
    low = np.sin(2 * np.pi * (62 * t + 9 * (1 - np.exp(-t * 28)))) * np.exp(-t * 11)
    light = rng.normal(0, 1, len(t)) * np.exp(-t * 95) * .22 + np.sin(2 * np.pi * 410 * t) * np.exp(-t * 60) * .18
    starts = set(np.cumsum((0,) + RUNS[:-1]))
    for r in range(rounds):
        for b in range(54):
            i = int((r * 54 + b) * step * rate)
            out[i:i + len(t)] += low if b in starts else light
    return Audio(out / abs(out).max(), rate=rate)


# --- art ----------------------------------------------------------------------------------------------
def golden_lines(img, ax, title, lw=1.8):
    h, w = img.shape[:2]
    ax.imshow(rgb(img)); ax.axis('off'); ax.set_title(title, fontsize=11)
    for t in (1 / PHI, 1 - 1 / PHI):
        for xy in (([w * t] * 2, [0, h]), ([0, w], [h * t] * 2)):
            ax.plot(*xy, color='white', lw=lw * 2, alpha=.55); ax.plot(*xy, color=GOLD, lw=lw)
    ax.set(xlim=(0, w), ylim=(h, 0))


def bold(ax, x, y, colour, lw=7):
    """A line that stands out on any picture: white edge, dark edge, bright middle."""
    for c, k in ((INK, 1.9), ('white', 1.5), (colour, .85)):
        ax.plot(x, y, color=c, lw=lw * k, solid_capstyle='butt')


def limb_steps(c, tolerance=.05):
    """Golden steps along a limb from the outside in: whole limb, lower part, end. Stops at the first miss."""
    end, mid, both, whole = c
    n = 0
    for r in (whole / both, both / mid, mid / end):
        if abs(r / PHI - 1) > tolerance:
            break
        n += 1
    return n


def near_every_ratio(ratios, ax, title, near=.05):
    """How many proportions are near phi, compared with every other number."""
    ratios, grid = np.asarray(ratios), np.linspace(1.05, 2.6, 400)
    share = np.array([(abs(ratios / g - 1) <= near).mean() for g in grid]) * 100
    phi = (abs(ratios / PHI - 1) <= near).mean() * 100
    ax.fill_between(grid, share, color=ROSE); ax.axvline(PHI, color=WINE, lw=2)
    ax.text(PHI + .02, share.max() * 1.05, f'φ: {phi:.0f}%', color=WINE, fontweight='bold')
    ax.set(title=f'{title} ({len(ratios)} proportions)', xlabel='ratio', ylabel=f'% within {near:.0%}', ylim=(0, share.max() * 1.2))
    return phi, share.max(), grid[share.argmax()]
