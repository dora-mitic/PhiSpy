"""The three tests from hypothesis.md, on study.json, and again with the rule from hypothesis_2.md, on repeats.json."""
import numpy as np
from scipy import stats

from phispy_draw import read_json

ALPHA, SHUFFLES = .05, 100_000


def holm(p):
    """p-values corrected for the number of tests."""
    order, out, worst = np.argsort(p), np.empty(len(p)), 0
    for k, i in enumerate(order):
        worst = max(worst, (len(p) - k) * p[i]); out[i] = min(1, worst)
    return out


def data(once=False):
    s = read_json('study.json')
    if once:                                                  # a repeated pattern counts once
        new = read_json('repeats.json')
        s = {n: dict(v, points=new[n]['points'], others=new[n]['others']) for n, v in s.items()}
    of = lambda g: [n for n in s if s[n]['group'] == g]
    ranked, ordinary = of('ranked'), of('ordinary')
    points = lambda names: np.array([s[n]['points'] for n in names], float)
    usual = lambda names: np.array([np.mean(s[n]['others']) for n in names])
    return s, ranked, ordinary, points, usual


def spearman_down(x, rank, rng):
    """Do higher values go with a better (lower) rank? One-sided shuffle test."""
    a, b = stats.rankdata(x), stats.rankdata(rank)
    a, b = a - a.mean(), b - b.mean()
    size = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    r = (a * b).sum() / size
    by_chance = np.array([(a * rng.permutation(b)).sum() for _ in range(SHUFFLES)]) / size
    return -r, (1 + (by_chance <= r + 1e-12).sum()) / (1 + SHUFFLES)


def more(a, b, rng):
    """Is a higher than b? Chance that a random one of a beats a random one of b, and a one-sided shuffle test on mean rank."""
    r = stats.rankdata(np.concatenate([a, b])); n = len(a)
    seen = r[:n].mean()
    by_chance = np.array([rng.permutation(r)[:n].mean() for _ in range(SHUFFLES)])
    return (r[:n].sum() - n * (n + 1) / 2) / (n * len(b)), (1 + (by_chance >= seen - 1e-12).sum()) / (1 + SHUFFLES)


def run(once=False):
    rng = np.random.default_rng(2026)
    s, ranked, ordinary, points, usual = data(once)
    place = np.array([int(n[:3]) for n in ranked])
    x, y = points(ranked), points(ordinary)
    r1, p1 = spearman_down(x, place, rng)
    r2, p2 = more(x, y, rng)
    beats = np.array([(np.array(s[n]['others']) < s[n]['points']).mean() + .5 * (np.array(s[n]['others']) == s[n]['points']).mean() for n in ranked])
    p3 = stats.wilcoxon(beats - .5, alternative='greater').pvalue
    fixed = holm([p1, p2, p3])
    share = lambda names: points(names) / np.maximum(usual(names), 1e-9)
    ok_r, ok_o = usual(ranked) > 0, usual(ordinary) > 0
    c1 = spearman_down(share(ranked)[ok_r], place[ok_r], rng); c2 = more(share(ranked)[ok_r], share(ordinary)[ok_o], rng)
    return dict(ranked=ranked, ordinary=ordinary, place=place, x=x, y=y, beats=beats, results=[
        ('1. Better liked, more golden points', f'correlation {r1:+.2f}', p1, fixed[0]),
        ('2. Ranked buildings beat ordinary ones', f'{r2:.0%} of pairs', p2, fixed[1]),
        ('3. φ beats other ratios on ranked buildings', f'φ beats {beats.mean():.0%} of them', p3, fixed[2])],
        checks=[('1, compared with an average ratio', f'correlation {c1[0]:+.2f}', c1[1]), ('2, compared with an average ratio', f'{c2[0]:.0%} of pairs', c2[1])])
