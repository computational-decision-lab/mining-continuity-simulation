#!/usr/bin/env python3
"""Publication plots from the same frozen summaries used by manuscript tables."""
import argparse
import csv
from datetime import date
import json
from pathlib import Path
import sys
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import textalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.figure_style import (BLUE, GRAY, INK, ORANGE, TEAL, POLICY_STYLE,
    SPREAD_STYLE, SUBSIDIES, dot_interval, legend, line_interval, pair,
    panel, read_table, save, select, share_axis, subsidy_axis, theme, WIDTH)


def figure_core(summary, out):
    fig, axes = pair()
    used = []
    for spread, style in SPREAD_STYLE.items():
        for axis, metric in zip(axes, ['active_hashrate', 'active_hhi']):
            records = [select(summary, family='core_D', metric=metric, cost_spread=spread,
                              subsidy_s=subsidy) for subsidy in SUBSIDIES]
            used.extend(records)
            line_interval(axis, SUBSIDIES, records, style)
    for axis, letter in zip(axes, 'ab'):
        subsidy_axis(axis)
        panel(axis, letter)
    axes[0].set_ylabel('Active capacity (share)')
    axes[0].set_ylim(-.035, 1.055)
    share_axis(axes[0])
    axes[1].set_ylabel('Active HHI (conditional)')
    axes[1].set_ylim(.17, 1.04)
    axes[1].set_yticks([.2, .4, .6, .8, 1])
    for axis, metric in zip(axes, ['active_hashrate', 'active_hhi']):
        values = [float(select(summary, family='core_D', metric=metric, cost_spread=spread,
                               subsidy_s=.5)['mean']) for spread in [1., 3.]]
        labels = [f'{100*value:.1f}%' if metric == 'active_hashrate' else f'{value:.3f}'
                  for value in values]
        curves = [line for line in axis.lines if len(line.get_xdata()) == len(SUBSIDIES)]
        result = textalloc.allocate(axis, [.5, .5], values, labels,
            x_lines=[line.get_xdata() for line in curves],
            y_lines=[line.get_ydata() for line in curves],
            x_scatter=np.tile(SUBSIDIES, len(curves)),
            y_scatter=np.concatenate([line.get_ydata() for line in curves]),
            textsize=8.5, textcolor=INK, linecolor=GRAY, linewidth=.6,
            min_distance=.025, max_distance=.22, margin=.012,
            nbr_candidates=1000, draw_all=False, priority_strategy=42,
            avoid_label_lines_overlap=True, avoid_crossing_label_lines=True)
        if any(position is None for position in result[0]):
            raise RuntimeError('Unable to place both half-subsidy headline labels')
    legend(fig, axes[1], 3)
    save(fig, 'fig2_core', out, used)


def figure_interactions(contrasts, out):
    fig = plt.figure(figsize=(WIDTH, 4.35))
    grid = fig.add_gridspec(2, 2, left=.13, right=.97, top=.94, bottom=.13,
                           hspace=.64, wspace=.53)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    used = []
    for axis, metric, label, letter in zip(axes,
            ['active_hashrate', 'active_hhi', 'net_profit_btc_per_hour'],
            ['Capacity interaction', 'Conditional HHI interaction', 'Profit interaction (normalized BTC/h)'], 'abc'):
        records = [select(contrasts, metric=metric, effect='interaction', cost_spread=1.5,
                          subsidy_s=subsidy) for subsidy in SUBSIDIES]
        used.extend(records)
        line_interval(axis, SUBSIDIES, records,
                      dict(color=ORANGE, marker='o', linestyle='-'))
        subsidy_axis(axis)
        axis.set_ylabel(label)
        axis.axhline(0, color=GRAY, linewidth=.8, linestyle='--')
        panel(axis, letter)
    axes[0].set_ylim(-.04, 1.09)
    axes[0].set_yticks([0, .25, .5, .75, 1])
    axes[1].set_ylim(-.61, .08)
    axes[1].set_yticks([-.6, -.4, -.2, 0])
    save(fig, 'fig4_interactions', out, used,
         'Paired interaction D-B-C+A; conditional HHI uses complete active four-cell pairs.')


def figure_strategies(summary, out):
    fig, axes = pair(top=.77, height=3.05)
    used = []
    for policy in ['always', 'instant', 'amortized', 'idle']:
        style = POLICY_STYLE[policy]
        family = 'core_D' if policy == 'amortized' else 'strategies'
        for axis, metric in zip(axes, ['net_profit_btc_per_hour', 'active_hashrate']):
            records = [select(summary, family=family, policy=policy, metric=metric,
                              cost_spread=1.5, subsidy_s=subsidy) for subsidy in SUBSIDIES]
            used.extend(records)
            line_interval(axis, SUBSIDIES, records, style)
    for axis, letter in zip(axes, 'ab'):
        subsidy_axis(axis)
        panel(axis, letter)
    axes[0].set_ylabel('Net profit (normalized BTC/h)')
    axes[0].axhline(0, color=GRAY, linewidth=.8, linestyle='--')
    axes[0].set_ylim(-16, 7)
    axes[0].set_yticks([-15, -10, -5, 0, 5])
    axes[1].set_ylabel('Active capacity (share)')
    axes[1].set_ylim(-.04, 1.07)
    share_axis(axes[1])
    legend(fig, axes[0], 2)
    save(fig, 'fig5_strategies', out, used)


def figure_data(out, snapshot):
    dates, fee = [], []
    source = Path(snapshot) / 'btc_daily.csv'
    with source.open() as stream:
        for row in csv.DictReader(stream):
            dates.append(date.fromisoformat(row['date']))
            fee.append(float(row['FeeTotNtv']) / 144)
    fig, axes = pair()
    boundaries = [0, int(.6*len(fee)), int(.8*len(fee)), len(fee)]
    used = []
    for j, (label, color, dash) in enumerate([
            ('Calibration', BLUE, '-'), ('Validation', ORANGE, '--'), ('Test', TEAL, '-.')]):
        lo, hi = boundaries[j:j+2]
        values = np.sort(fee[lo:hi])
        axes[0].plot(dates[lo:hi], fee[lo:hi], linewidth=.65, color=color)
        axes[1].step(values, np.arange(1, len(values)+1)/len(values), where='post',
                     label=label, color=color, linestyle=dash, linewidth=1.2)
        used.append(dict(source=str(source), split=label, n=hi-lo, first_date=str(dates[lo]),
                         last_date=str(dates[hi-1]), transform='FeeTotNtv / 144'))
    for boundary in boundaries[1:-1]:
        axes[0].axvline(dates[boundary], color=GRAY, linewidth=.7, linestyle='--')
    axes[0].set_yscale('log')
    axes[0].xaxis.set_major_locator(mdates.YearLocator(3))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0].set_xlim(dates[0], dates[-1])
    axes[0].set_xlabel('Year')
    axes[0].set_ylabel('Fee mark (BTC, log scale)')
    axes[1].set_xscale('log')
    axes[1].set_xlabel('Fee mark (BTC, log scale)')
    axes[1].set_ylabel('Cumulative probability')
    axes[1].set_ylim(-.025, 1.055)
    axes[1].set_yticks([0, .25, .5, .75, 1])
    for axis, letter in zip(axes, 'ab'):
        axis.grid(axis='y')
        panel(axis, letter)
    legend(fig, axes[1], 3)
    save(fig, 'fig1_data', out, used, 'Descriptive empirical data; no inferential intervals.')


def figure_feedback(summary, out):
    fig, axes = pair(height=2.9, left=.31, bottom=.22, top=.88, space=.30)
    used = []
    worlds = [(False, False), (False, True), (True, False), (True, True)]
    labels = ['External fees\nFixed difficulty', 'External fees\nRetargeting',
              'Fee queue\nFixed difficulty', 'Fee queue\nRetargeting']
    for j, (axis, metric) in enumerate(zip(axes, ['active_hashrate', 'net_profit_btc_per_hour'])):
        for y, (endogenous, retarget) in enumerate(worlds):
            record = select(summary, family='core_D' if endogenous and retarget else 'feedback',
                            subsidy_s=.5, cost_spread=1.5, metric=metric,
                            endogenous_fees=endogenous, adjust_difficulty=retarget)
            used.append(record)
            dot_interval(axis, [y], [record],
                         dict(color=BLUE if endogenous else GRAY,
                              marker='s' if retarget else 'o'), horizontal=True)
        axis.set_ylim(3.6, -.6)
        axis.set_yticks(range(4), labels if j == 0 else [])
        axis.grid(axis='x')
        axis.tick_params(axis='y', length=0)
        panel(axis, 'ab'[j])
    axes[0].set_xlim(-.01, .24)
    axes[0].set_xticks([0, .1, .2], ['0%', '10%', '20%'])
    axes[0].set_xlabel('Active capacity\n(share)')
    axes[1].set_xlim(-.12, 2.85)
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xlabel('Net profit\n(normalized BTC/h)')
    axes[1].axvline(0, color=GRAY, linewidth=.7, linestyle='--')
    save(fig, 'fig3_feedback', out, used,
         'Color encodes external/queue fee environment; marker encodes fixed/retargeted difficulty.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    parser.add_argument('--snapshot', default='data/snapshots/coinmetrics_btc_20261013')
    args = parser.parse_args()
    directory = Path(args.directory)
    out = directory / 'figures'
    theme()
    summary, contrasts = read_table(directory / 'summary.csv'), read_table(directory / 'contrasts.csv')
    figure_data(out, args.snapshot)
    figure_core(summary, out)
    figure_interactions(contrasts, out)
    figure_strategies(summary, out)
    figure_feedback(summary, out)
    print(json.dumps({'figures': sorted(p.name for p in out.glob('*.pdf'))}))


if __name__ == '__main__':
    main()
