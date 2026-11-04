#!/usr/bin/env python3
"""Recompute paired activity decompositions from frozen mechanism paths."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/headline'
OUT = ROOT / 'paper/generated'
sys.path.insert(0, str(ROOT))
from scripts.figure_style import BLUE, GRAY, ORANGE, TEAL, WIDTH, dot_interval, panel, save, theme
from scripts.publication_table_rows import feedback_rows

WORLDS = [
    ('external_fixed', 'External fees / fixed difficulty'),
    ('external_retarget', 'External fees / retargeting'),
    ('queue_fixed', 'Fee queue / fixed difficulty'),
    ('queue_retarget', 'Fee queue / retargeting'),
]
METRICS = ['active_hashrate', 'positive_share', 'conditional_capacity', 'active_hhi']
WORLD_BY_FLAGS = {(False, False): 'external_fixed', (False, True): 'external_retarget',
                  (True, False): 'queue_fixed', (True, True): 'queue_retarget'}


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def bootstrap(values, seed, repeats=10000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), (repeats, len(values)))
    means = values[picks].mean(axis=1)
    return dict(n=len(values), mean=float(values.mean()),
                ci_low=float(np.quantile(means, .025)),
                ci_high=float(np.quantile(means, .975)))


def summarize_cell(run_records, world, spread):
    selected = [r for r in run_records
                if WORLD_BY_FLAGS[(bool(r['config']['endogenous_fees']),
                                   bool(r['config']['adjust_difficulty']))] == world
                and float(r['config']['cost_spread']) == spread]
    selected.sort(key=lambda r: r['replicate'])
    assert len(selected) == 80
    h = np.array([r['summary']['active_hashrate'] for r in selected])
    p = np.array([1-r['summary']['zero_hashrate_share'] for r in selected])
    hhi_values = [r['summary']['active_hhi'] for r in selected]
    active = np.array([value is not None for value in hhi_values])
    # Roundoff in the saved time share can leave a ~1e-13 positive residual
    # for a path with no event-level activity. HHI's explicit missingness is
    # the authoritative indicator for these nearly-zero paths.
    assert np.all(np.abs(h[~active]) < 1e-10)
    assert np.all(np.abs(p[~active]) < 1e-10)
    h[~active] = 0.0
    p[~active] = 0.0
    assert np.all((p >= 0) & (p <= 1))
    assert np.allclose(h, p*np.divide(h, p, out=np.zeros_like(h), where=p > 0), atol=1e-12)
    c = float(h.sum()/p.sum()) if p.sum() else None
    hh = np.array([value if value is not None else np.nan for value in hhi_values], dtype=float)
    assert np.array_equal(np.isnan(hh), ~active)
    return dict(world=world, spread=spread, n=len(selected), active=h, positive=p,
                conditional=c, hhi=hh, hhi_n=int(active.sum()),
                mean_h=float(h.mean()), mean_p=float(p.mean()),
                all_idle=float(1-p.mean()),
                mean_hhi=float(np.nanmean(hh)) if active.any() else None)


def paired_decomposition(left, right, world_index):
    h0, h1 = left['active'], right['active']
    p0, p1 = left['positive'], right['positive']
    n = len(h0)
    rng = np.random.default_rng(20261102 + world_index*101)
    picks = rng.integers(0, n, (20000, n))
    h0b, h1b = h0[picks], h1[picks]
    p0b, p1b = p0[picks], p1[picks]
    m0, m1 = h0b.mean(axis=1), h1b.mean(axis=1)
    q0, q1 = p0b.mean(axis=1), p1b.mean(axis=1)
    c0 = np.divide(m0, q0, out=np.full_like(m0, np.nan), where=q0 > 0)
    c1 = np.divide(m1, q1, out=np.full_like(m1, np.nan), where=q1 > 0)
    total = m1-m0
    extensive = .5*(c0+c1)*(q1-q0)
    intensive = .5*(q0+q1)*(c1-c0)
    assert np.allclose(total, extensive+intensive, atol=2e-14, equal_nan=False)
    point0, point1 = left['mean_h'], right['mean_h']
    ppoint0, ppoint1 = left['mean_p'], right['mean_p']
    cpoint0, cpoint1 = left['conditional'], right['conditional']
    point = {
        'active_hashrate': point1-point0,
        'positive_share': ppoint1-ppoint0,
        'conditional_capacity': cpoint1-cpoint0,
        'extensive_contribution': .5*(cpoint0+cpoint1)*(ppoint1-ppoint0),
        'intensive_contribution': .5*(ppoint0+ppoint1)*(cpoint1-cpoint0),
    }
    values = {
        'active_hashrate': total,
        'positive_share': q1-q0,
        'conditional_capacity': c1-c0,
        'extensive_contribution': extensive,
        'intensive_contribution': intensive,
    }
    out = {}
    for metric, estimate in point.items():
        x = values[metric]
        finite = x[np.isfinite(x)]
        assert len(finite) == len(x), metric
        out[metric] = dict(n=n, mean=float(estimate),
                           ci_low=float(np.quantile(finite, .025)),
                           ci_high=float(np.quantile(finite, .975)))
    # Conditional HHI uses only common active paths, then resamples those paths.
    keep = ~np.isnan(left['hhi']) & ~np.isnan(right['hhi'])
    hhi_diffs = right['hhi'][keep]-left['hhi'][keep]
    hhi_draws = hhi_diffs[rng.integers(0, len(hhi_diffs), (20000, len(hhi_diffs)))].mean(axis=1)
    out['active_hhi'] = dict(n=len(hhi_diffs), mean=float(hhi_diffs.mean()),
                            ci_low=float(np.quantile(hhi_draws, .025)),
                            ci_high=float(np.quantile(hhi_draws, .975)))
    out['active_hhi']['complete_active_pairs'] = int(keep.sum())
    return out


def write_table(cells):
    labels = dict(WORLDS)
    table = []
    for world, _ in WORLDS:
        for spread in (1.0, 3.0):
            c = cells[(world, spread)]
            hhi = '--' if c['mean_hhi'] is None else f"{c['mean_hhi']:.3f} ({c['hhi_n']}/{c['n']})"
            table.append(f"{labels[world]} & {int(spread)} & {c['mean_h']:.3f} & {c['mean_p']:.3f} & "
                         f"{c['conditional']:.3f} & {c['all_idle']:.3f} & {hhi} \\\\")
    (OUT/'mechanism_factorial_table.tex').write_text(feedback_rows('\n'.join(table)))


def write_figure(contrasts):
    labels = ['External / fixed D', 'External / retargeted D',
              'Queue / fixed D', 'Queue / retargeted D']
    panels = [
        ('active_hashrate', 'Change in average active capacity', BLUE, (-.05, .80), [0, .2, .4, .6, .8]),
        ('extensive_contribution', 'Shapley: activity share', TEAL, (-.05, .80), [0, .2, .4, .6, .8]),
        ('intensive_contribution', 'Shapley: conditional capacity', ORANGE, (-.30, .10), [-.3, -.2, -.1, 0, .1]),
        ('active_hhi', 'Change in conditional active HHI', GRAY, (-.05, .60), [0, .2, .4, .6]),
    ]
    fig = plt.figure(figsize=(WIDTH, 4.45))
    grid = fig.add_gridspec(2, 2, left=.31, right=.95, top=.92, bottom=.13,
                            hspace=.62, wspace=.38)
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    used = []
    for axis, (metric, xlabel, color, xlim, xticks), letter in zip(axes, panels, 'abcd'):
        records = []
        for world, _ in WORLDS:
            row = dict(contrasts[world][metric])
            row['world'] = world
            row['metric'] = metric
            row['_source'] = str(RESULTS.relative_to(ROOT) / 'decomposition_contrasts.json')
            records.append(row)
        used.extend(records)
        dot_interval(axis, range(4), records, dict(color=color, marker='o'), horizontal=True)
        axis.axvline(0, color=GRAY, linewidth=.7, linestyle='--')
        axis.set_yticks(range(4), labels if letter in ('a', 'b') else [])
        axis.set_ylim(3.55, -.55)
        axis.set_xlim(*xlim)
        axis.set_xticks(xticks)
        axis.set_xlabel(xlabel)
        axis.grid(axis='x')
        axis.tick_params(axis='y', length=0)
        panel(axis, letter)
    save(fig, 'figS4_mechanism_factorial', ROOT/'paper', used,
         'Spread-three minus homogeneous contrasts across four feedback worlds. Panels b and c are exact symmetric Shapley contributions to the pooled mean-capacity contrast. The conditional-capacity component includes selection/composition changes and is not a within-path causal effect. HHI remains undefined for all-idle paths; its contrast uses common-active paired paths.')


def main():
    verification = json.loads((RESULTS/'verification.json').read_text())
    assert verification['status'] == 'passed' and verification['evaluations'] == 640
    records = [json.loads(line) for line in (RESULTS/'runs.jsonl').read_text().splitlines() if line.strip()]
    cells = {}
    for world, _ in WORLDS:
        for spread in (1.0, 3.0):
            cells[(world, spread)] = summarize_cell(records, world, spread)
    contrasts = {world: paired_decomposition(cells[(world, 1.0)], cells[(world, 3.0)], i)
                 for i, (world, _) in enumerate(WORLDS)}
    write_table(cells)
    (RESULTS/'decomposition_contrasts.json').write_text(json.dumps(contrasts, indent=2)+'\n')
    (RESULTS/'decomposition_cells.json').write_text(json.dumps([
        {k: (float(v) if isinstance(v, np.floating) else v)
         for k, v in c.items() if k not in ('active', 'positive', 'hhi')}
        for c in cells.values()], indent=2)+'\n')
    write_figure(contrasts)
    print(json.dumps(dict(status='passed', evaluations=len(records), paired_replicates=80,
                          worlds=len(WORLDS), decomposition='exact symmetric two-factor Shapley',
                          figure='paper/figS4_mechanism_factorial.pdf'), indent=2))


if __name__ == '__main__':
    theme()
    main()
