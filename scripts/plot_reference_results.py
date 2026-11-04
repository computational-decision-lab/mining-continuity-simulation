#!/usr/bin/env python3
"""Export diagnostic figures from recorded synthetic results; no empirical claims."""

import argparse
import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference_model.experiments import derive_seed, describe_paired


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    directory = args.results/'figures'
    directory.mkdir(exist_ok=True)
    outputs = []

    def save(fig, name):
        for extension in ('svg', 'pdf', 'png'):
            target = directory/f'{name}.{extension}'
            fig.savefig(target, dpi=170, bbox_inches='tight')
            outputs.append(target)
        plt.close(fig)

    network_path = args.results/'network_results.csv'
    records = read_csv(network_path)
    first_spread = records[0]['cost_spread']
    records = [r for r in records if r['cost_spread'] == first_spread]
    levels = sorted({float(r['subsidy_s']) for r in records})
    cells = {'A': ('Threshold, external', '#0072B2', '--'),
             'B': ('Tabular Q, external', '#56B4E9', '-'),
             'C': ('Threshold, feedback', '#D55E00', '--'),
             'D': ('Tabular Q, feedback', '#009E73', '-')}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout='constrained')
    for ax, metric, title in zip(axes, ('net_profit_per_hour', 'active_hashrate_time_weighted'),
                                  ('Calendar-time net profit', 'Time-weighted active hashrate')):
        for cell, (label, color, style) in cells.items():
            averages, lows, highs = [], [], []
            for subsidy in levels:
                rows = [r for r in records if r['cell'] == cell and float(r['subsidy_s']) == subsidy]
                bundles = sorted({r['bundle_id'] for r in rows})
                values = [mean(float(r[metric]) for r in rows if r['bundle_id'] == bundle) for bundle in bundles]
                desc = describe_paired(values, 1000, derive_seed(901, cell, subsidy, metric))
                averages.append(desc['mean'])
                lows.append(desc['mean']-desc['ci_low'])
                highs.append(desc['ci_high']-desc['mean'])
            ax.errorbar(levels, averages, yerr=(lows, highs), color=color, linestyle=style,
                        marker='o', capsize=3, linewidth=1.5, label=label)
        ax.set(xlabel='Relative subsidy s', title=title)
        ax.grid(axis='y', alpha=0.2)
    axes[0].axhline(0, color='#666666', linewidth=0.7)
    axes[0].set_ylabel('Normalized currency / hour')
    axes[1].set_ylabel('Fraction of installed capacity')
    axes[1].set_ylim(-0.025, 1.025)
    axes[1].legend(fontsize=8, loc='best')
    fig.suptitle('SYNTHETIC reference check: short training, accelerated clocks', fontsize=11)
    save(fig, 'synthetic_learning_feedback')

    theory_path = args.results/'analytic_subsidy_scan.csv'
    theory = read_csv(theory_path)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), layout='constrained')
    for state, ax in enumerate(axes):
        for switched, direction, color, style, label in (
            ('True', 'down', '#D55E00', '-', 'Switch costs, descending'),
            ('True', 'up', '#0072B2', '--', 'Switch costs, ascending'),
            ('False', 'up', '#666666', ':', 'Zero switch costs'),
        ):
            rows = [r for r in theory if r['switching_costs'] == switched and r['direction'] == direction
                    and int(r['demand_state']) == state]
            subsidies = sorted({float(r['subsidy_s']) for r in rows})
            active = [0.5*sum(int(r['operating']) for r in rows if float(r['subsidy_s']) == s) for s in subsidies]
            ax.step(subsidies, active, where='mid', color=color, linestyle=style, label=label)
        ax.set(xlabel='Relative subsidy s', ylabel='Operating capacity fraction',
               title=f'Absorbing demand state {state}', ylim=(-0.025, 1.025))
        ax.grid(axis='y', alpha=0.2)
    axes[1].legend(fontsize=8)
    fig.suptitle('Analytical switching-cost persistence: fixed ease, no strategic feedback', fontsize=11)
    save(fig, 'analytic_switching_persistence')

    path_file = args.results/'path_plateau_summary.csv'
    paths = read_csv(path_file)
    variants = [('full', 'Both feedbacks'), ('zero_operating_switch_cost', 'Zero operating switch cost'),
                ('zero_all_transition_cost', 'Zero transition costs'), ('fixed_difficulty', 'Fixed difficulty')]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), layout='constrained')
    config = json.loads((args.results/'config.json').read_text(encoding='utf-8'))
    turning = config['path_levels'].index(min(config['path_levels']))
    for (variant, label), ax in zip(variants, axes.flat):
        for direction, color, style in (('down', '#D55E00', '-'), ('up', '#0072B2', '--')):
            rows = [r for r in paths if r['variant'] == variant and
                    (int(r['plateau']) <= turning if direction == 'down' else int(r['plateau']) > turning)]
            subsidies = sorted({float(r['subsidy_s']) for r in rows})
            averages = [mean(float(r['active_hashrate']) for r in rows if float(r['subsidy_s']) == s) for s in subsidies]
            ax.plot(subsidies, averages, color=color, linestyle=style, marker='o', label=direction)
        ax.set(xlabel='Current relative subsidy s', ylabel='Mean active capacity', title=label,
               ylim=(-0.025, 1.025))
        ax.grid(axis='y', alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('SYNTHETIC finite-time path gaps; stationary hysteresis not tested', fontsize=11)
    save(fig, 'finite_time_path_gap')

    manifest = json.loads((args.results/'manifest.json').read_text(encoding='utf-8'))
    provenance = dict(evidence_status='synthetic_reference_only', config_id=manifest['config_id'],
                      source_sha256=manifest['source_sha256'], matplotlib_version=matplotlib.__version__,
                      plotting_script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                      input_sha256={p.name: sha256(p.read_bytes()).hexdigest()
                                    for p in (network_path, theory_path, path_file)},
                      output_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in outputs})
    (directory/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    print(f'Exported {len(outputs)} diagnostic figure files to {directory}')


if __name__ == '__main__':
    main()
