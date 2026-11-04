#!/usr/bin/env python3
"""Consistent vector mechanism, learning, matching and diagnostic figures."""
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.figure_style import (BLUE, GRAY, INK, ORANGE, TEAL, WIDTH, POLICY_STYLE,
    SPREAD_STYLE, SUBSIDIES, arrays, dot_interval, legend, line_interval, pair,
    panel, read_table, save, select, share_axis, subsidy_axis, theme)

OUT = Path('paper')


def framework():
    fig, axis = plt.subplots(figsize=(WIDTH, 3.6))
    fig.subplots_adjust(left=.025, right=.975, top=.97, bottom=.035)
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 7)
    axis.axis('off')
    fig._publication_containers = []
    def box(x, y, width, height, heading, body, external=False):
        rectangle = Rectangle((x, y), width, height, linewidth=.85,
                                 edgecolor=BLUE if not external else GRAY,
                                 facecolor='white', linestyle='--' if external else '-')
        axis.add_patch(rectangle)
        title = axis.text(x+width/2, y+height-.30, heading, ha='center', va='center',
                  fontsize=9, weight='bold')
        content = axis.text(x+width/2, y+height/2-.22, body, ha='center', va='center',
                  fontsize=8.5, linespacing=1.35)
        fig._publication_containers.append((rectangle, [title, content]))
    box(.15, 3.25, 2.65, 1.50, 'Operators', 'Run / wait: 1 min\nDaily readiness:\nkeep / withdraw')
    box(3.30, 3.45, 2.60, 1.10, 'Active capacity', r'$H_t=\sum_i h_i o_i$')
    box(6.47, 3.45, 2.35, 1.10, 'Block events', r'$\lambda_t=6H_t/D_t$')
    box(9.22, 3.25, 3.70, 1.50, 'Fee queue', 'Capacity-limited service\nCalendar-time expiration')
    box(5.72, 1.00, 3.85, 1.28, 'Difficulty', '$D_t$: retarget after\n2,016 blocks')
    box(9.22, 5.52, 3.70, 1.13, 'External demand', 'Fee marks / workload', external=True)
    def arrow(start, end, color=GRAY, connection='arc3,rad=0', dashed=False):
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=10,
                                      linewidth=.95, color=color, connectionstyle=connection,
                                      linestyle='--' if dashed else '-'))
    arrow((2.80, 4.0), (3.30, 4.0))
    arrow((5.90, 4.0), (6.47, 4.0))
    arrow((8.82, 4.0), (9.22, 4.0))
    arrow((11.07, 5.52), (11.07, 4.75))
    arrow((7.65, 3.45), (7.65, 2.28))
    # Feedback paths are routed outside the economic state boxes.
    fee_path = MplPath([(9.53, 4.75), (9.53, 5.32), (1.48, 5.32), (1.48, 4.75)],
                       [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO])
    axis.add_patch(FancyArrowPatch(path=fee_path, arrowstyle='-|>', mutation_scale=10,
                                  linewidth=.95, color=ORANGE, linestyle='--'))
    axis.text(4.95, 5.10, 'Observed fee opportunity', ha='center', fontsize=8.5)
    arrow((5.72, 1.65), (1.48, 3.25), color=ORANGE,
          connection='angle,angleA=180,angleB=-90,rad=0', dashed=True)
    axis.text(2.34, .99, 'Difficulty feedback', ha='center', fontsize=8.5)
    arrow((7.65, 2.28), (7.65, 3.45), color=BLUE,
          connection='arc3,rad=-.4', dashed=True)
    axis.text(8.97, 2.77, 'Block intensity', ha='center', fontsize=8.5)
    save(fig, 'fig0_framework', OUT, note='Specified model mechanism; external user fee marks are not an endogenous bidding equilibrium. Actors use observed states and own costs; no future shock input.')


def learning():
    rows = read_table('results/learning_20261013/summary.csv')
    names = ['high_spread1p5', 'transition_spread1p5', 'low_spread1p5',
             'transition_homogeneous', 'transition_spread3', 'smooth_transition']
    labels = ['High subsidy', 'Half subsidy', 'Quarter subsidy',
              'Half: equal costs', 'Half: cost ratio 3', 'Half: fee smoothing']
    fig, axes = pair(height=3.3, left=.32, bottom=.19, top=.82, space=.30)
    used = []
    for j, (axis, metric) in enumerate(zip(axes, ['net_profit_btc_per_hour', 'active_hashrate'])):
        for policy, offset in [('selected_threshold', -.12), ('PPO', .12)]:
            records = [select(rows, name=name, policy=policy, metric=metric) for name in names]
            used.extend(records)
            dot_interval(axis, range(6), records, POLICY_STYLE[policy], horizontal=True, offset=offset)
        axis.set_yticks(range(6), labels if j == 0 else [])
        axis.set_ylim(5.55, -.55)
        axis.tick_params(axis='y', length=0)
        axis.grid(axis='x')
        axis.axvline(0, color=GRAY, linewidth=.7, linestyle='--')
        panel(axis, 'ab'[j])
    axes[0].set_xlim(-2.35, 5.0)
    axes[0].set_xticks([-2, 0, 2, 4])
    axes[0].set_xlabel('Net profit\n(normalized BTC/h)')
    axes[1].set_xlim(-.04, 1.02)
    axes[1].set_xticks([0, .5, 1], ['0%', '50%', '100%'])
    axes[1].set_xlabel('Active capacity\n(share)')
    legend(fig, axes[0], 2)
    save(fig, 'fig6_learning', OUT, used,
         'Ten independent training roots, five nested test paths each; validation-selected frozen policies.')


def composition():
    rows = read_table('results/ce_final_20261013/summary.csv')
    fig, axes = pair()
    used = []
    for family, label, style in [
        ('core_D', 'Subsidy decline', dict(color=BLUE, marker='s', linestyle='-')),
        ('matched_endogenous', 'Reference reward matched', dict(color=ORANGE, marker='o', linestyle='--')),
    ]:
        for axis, metric in zip(axes, ['active_hashrate', 'eta_realized']):
            records = [select(rows, family=family, metric=metric, cost_spread=1.5,
                              subsidy_s=subsidy) for subsidy in SUBSIDIES]
            used.extend(records)
            line_interval(axis, SUBSIDIES, records, dict(style, label=label))
    for axis, letter in zip(axes, 'ab'):
        subsidy_axis(axis)
        axis.set_ylim(-.035, 1.055)
        share_axis(axis)
        panel(axis, letter)
    axes[0].set_ylabel('Active capacity (share)')
    axes[1].set_ylabel('Realized fee share')
    legend(fig, axes[0], 2)
    save(fig, 'figS2_composition', OUT, used,
         'Fixed pre-response reward matching; realized receipts remain endogenous.')


def deviations():
    source = Path('results/deviations_20261013/summary.json')
    rows = json.loads(source.read_text())
    for row in rows:
        row['_source'] = str(source)
    order = ['high_spread1p5', 'transition_spread1p5', 'low_spread1p5', 'smooth_transition']
    labels = ['High subsidy', 'Half subsidy', 'Quarter subsidy', 'Half: fee smoothing']
    records = [select(rows, name=name) for name in order]
    fig, axis = plt.subplots(figsize=(WIDTH, 2.7))
    fig.subplots_adjust(left=.31, right=.965, top=.93, bottom=.24)
    dot_interval(axis, range(4), records, dict(color=ORANGE, marker='o'), horizontal=True)
    axis.set_yticks(range(4), labels)
    axis.set_ylim(3.55, -.55)
    axis.tick_params(axis='y', length=0)
    axis.set_xlabel('Individual deviation gain (normalized BTC/h)')
    axis.set_xlim(-.20, 2.85)
    axis.set_xticks([0, 1, 2])
    axis.axvline(0, color=GRAY, linewidth=.8, linestyle='--')
    axis.grid(axis='x')
    save(fig, 'figS3_deviations', OUT, records,
         'Restricted, validation-selected unilateral responses; ten independent root bundles, not 50 independent operators.')


def cost_diagnostics():
    summary = read_table('results/cost_robustness_review_20261013/summary.csv')
    contrasts = read_table('results/cost_robustness_review_20261013/contrasts.csv')
    fig = plt.figure(figsize=(WIDTH, 4.7))
    grid = fig.add_gridspec(2, 2, left=.305, right=.96, top=.94, bottom=.14,
                           hspace=.58, wspace=.32)
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    names = ['spread3_vs1_default', 'spread3_vs1_reverse', 'spread3_vs1_random', 'spread3_vs1_equal_capacity']
    labels = ['Default ranks', 'Reverse ranks', 'Random ranks', 'Equal capacities']
    used = []
    for j, metric in enumerate(['active_hashrate', 'active_hhi']):
        records = [select(contrasts, contrast=name, metric=metric) for name in names]
        used.extend(records)
        dot_interval(axes[j], range(4), records, dict(color=BLUE, marker='s'), horizontal=True)
        axes[j].set_ylim(3.5, -.5)
        axes[j].set_yticks(range(4), labels if j == 0 else [])
        axes[j].set_xlim(-.025, .65 if j else .48)
        axes[j].set_xticks([0, .2, .4] if j == 0 else [0, .25, .5])
        axes[j].axvline(0, color=GRAY, linewidth=.7, linestyle='--')
        axes[j].set_xlabel('Capacity change\n(share)' if j == 0 else 'Conditional HHI\nchange')
    for j, metric in enumerate(['active_hashrate', 'active_hhi']):
        axis = axes[j+2]
        for y, spread in enumerate([1., 1.5, 3.]):
            row = select(summary, split='test', cost_spread=spread, cost_order='ascending', metric=metric)
            used.append(row)
            if j == 0:
                dot_interval(axis, [y], [row], SPREAD_STYLE[spread], horizontal=True)
            else:
                axis.plot(float(row['mean']), y, color=SPREAD_STYLE[spread]['color'],
                          marker=SPREAD_STYLE[spread]['marker'], markerfacecolor='white')
                axis.text(1.10, y, f"{row['n']}/30", fontsize=8.5, va='center', ha='left')
        axis.set_ylim(2.5, -.5)
        axis.set_yticks(range(3), ['Cost ratio 1', 'Cost ratio 1.5', 'Cost ratio 3'] if j == 0 else [])
        axis.set_xlabel('Later-fee capacity\n(share)' if j == 0 else 'Later-fee HHI\n(descriptive)')
        if j == 0:
            axis.set_xlim(-.001, .021)
            axis.set_xticks([0, .01, .02], ['0%', '1%', '2%'])
        else:
            axis.set_xlim(-.02, 1.42)
            axis.set_xticks([0, .5, 1])
    for axis, letter in zip(axes, 'abcd'):
        axis.grid(axis='x')
        axis.tick_params(axis='y', length=0)
        panel(axis, letter)
    save(fig, 'figS1_cost_diagnostics', OUT, used,
         'a,b: calibration spread-three minus homogeneous paired contrasts; c: later-fee capacity on all 30 paths; d: conditional HHI means only, with eligible path counts. No HHI intervals or cross-condition inference from sparse activity.')


def mechanism_factorial():
    """Plot the extensive/intensive decomposition of the spread contrast."""
    contrasts = read_table('results/headline/paired_spread_contrasts.csv')
    worlds = ['external_fixed', 'external_retarget', 'queue_fixed', 'queue_retarget']
    labels = ['External / fixed', 'External / retarget', 'Queue / fixed', 'Queue / retarget']
    metrics = [
        ('active_hashrate', 'Average active capacity\nchange'),
        ('positive_share', 'Positive-activity time\nchange'),
        ('conditional_capacity', 'Capacity conditional\non activity'),
        ('active_hhi', 'Conditional active HHI\nchange'),
    ]
    fig = plt.figure(figsize=(WIDTH, 4.45))
    grid = fig.add_gridspec(2, 2, left=.23, right=.97, top=.92, bottom=.13,
                            hspace=.62, wspace=.46)
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    used = []
    for axis, (metric, ylabel), letter in zip(axes, metrics, 'abcd'):
        rows = [select(contrasts, world=world, metric=metric) for world in worlds]
        used.extend(rows)
        dot_interval(axis, range(4), rows, dict(color=ORANGE, marker='o'), horizontal=True)
        axis.axvline(0, color=GRAY, linewidth=.7, linestyle='--')
        axis.set_yticks(range(4), labels if metric in ('active_hashrate', 'positive_share') else [])
        axis.set_ylim(3.55, -.55)
        axis.tick_params(axis='y', length=0)
        axis.grid(axis='x')
        axis.set_xlabel(ylabel)
        panel(axis, letter)
        if metric in ('active_hashrate', 'positive_share'):
            axis.set_xlim(-.05, .80)
            axis.set_xticks([0, .2, .4, .6, .8])
        elif metric == 'conditional_capacity':
            axis.set_xlim(-.65, .05)
            axis.set_xticks([-.6, -.4, -.2, 0])
        else:
            axis.set_xlim(-.05, .60)
            axis.set_xticks([0, .2, .4, .6])
    save(fig, 'figS4_mechanism_factorial', OUT, used,
         'Spread-three minus homogeneous paired contrasts across four feedback worlds. The extensive-margin change is the positive-activity share; the conditional-capacity panel is an intensive/composition diagnostic. HHI remains conditional on positive activity and uses the eligible paired paths reported in the table.')


if __name__ == '__main__':
    theme()
    framework()
    learning()
    composition()
    deviations()
    cost_diagnostics()
    mechanism_factorial()
