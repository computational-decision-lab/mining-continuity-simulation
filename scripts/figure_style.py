"""One publication style, numeric trace and text-layout audit for all figures."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 372 / 72.27  # Springer's 31pc manuscript text area, in inches.
BLUE, ORANGE, TEAL = '#0072B2', '#D55E00', '#009E73'
GRAY, INK, GRID = '#66717E', '#20252B', '#E5E8EB'
SPREAD_STYLE = {
    1.0: dict(color=GRAY, marker='o', linestyle='-', label='Cost ratio 1'),
    1.5: dict(color=BLUE, marker='s', linestyle='--', label='Cost ratio 1.5'),
    3.0: dict(color=ORANGE, marker='^', linestyle='-.', label='Cost ratio 3'),
}
POLICY_STYLE = {
    'always': dict(color=GRAY, marker='D', linestyle=':', label='Continuous'),
    'instant': dict(color=TEAL, marker='^', linestyle='-.', label='Instant threshold'),
    'amortized': dict(color=BLUE, marker='s', linestyle='-', label='Cost-aware threshold'),
    'selected_threshold': dict(color=BLUE, marker='s', linestyle='-', label='Selected threshold'),
    'PPO': dict(color=ORANGE, marker='o', linestyle='--', label='PPO'),
    'idle': dict(color=INK, marker='x', linestyle='--', label='Withdrawn'),
}
SUBSIDIES = np.array([1., .75, .5, .25, .125, 0.])


def theme():
    styles = ROOT / 'paper/styles/scienceplots'
    plt.style.use([str(styles / 'science.mplstyle'), str(styles / 'no-latex.mplstyle')])
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'legend.fontsize': 8.5, 'axes.titlesize': 9, 'mathtext.fontset': 'dejavusans',
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.edgecolor': GRAY, 'axes.linewidth': .65, 'axes.axisbelow': True,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.top': False, 'ytick.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.minor.visible': False, 'ytick.minor.visible': False,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'lines.linewidth': 1.3, 'lines.markersize': 4.5, 'lines.markeredgewidth': .65,
        'grid.color': GRID, 'grid.linewidth': .5, 'grid.alpha': 1,
        'legend.frameon': False, 'legend.handlelength': 1.8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'svg.hashsalt': 'pow-ce-publication', 'figure.dpi': 150,
        'savefig.bbox': None, 'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })


def read_table(path):
    path = Path(path)
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['_source'] = str(path.relative_to(ROOT)) if path.is_absolute() else str(path)
    return rows


def select(rows, **where):
    def matches(row):
        for key, value in where.items():
            if isinstance(value, (float, int)) and not isinstance(value, bool):
                if float(row[key]) != value:
                    return False
            elif row[key] != str(value):
                return False
        return True
    found = [row for row in rows if matches(row)]
    if len(found) != 1:
        raise ValueError(f'Expected one summary row for {where}, got {len(found)}')
    return found[0]


def arrays(records):
    def value(row, key):
        raw = row.get(key)
        return float(raw) if raw not in ('', None, 'None', 'nan') else np.nan
    return tuple(np.array([value(row, key) for row in records]) for key in ('mean', 'ci_low', 'ci_high'))


def pair(height=2.9, top=.83, bottom=.21, left=.13, space=.52):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, height))
    fig.subplots_adjust(left=left, right=.975, top=top, bottom=bottom, wspace=space)
    return fig, axes


def panel(axis, letter):
    axis.text(0, 1.055, letter, transform=axis.transAxes, fontsize=10, weight='bold',
              ha='left', va='bottom', clip_on=False, gid='panel-label')


def share_axis(axis, which='y'):
    obj = axis.yaxis if which == 'y' else axis.xaxis
    obj.set_major_locator(FixedLocator([0, .25, .5, .75, 1]))
    obj.set_major_formatter(PercentFormatter(1, decimals=0))


def subsidy_axis(axis):
    axis.set_xlim(1.04, -.04)
    axis.set_xticks([1, .75, .5, .25, 0], ['1', '.75', '.5', '.25', '0'])
    axis.set_xlabel(r'Subsidy ratio $s=S/S_0$')
    axis.grid(axis='y')


def line_interval(axis, x, records, style, band=True):
    mean, low, high = arrays(records)
    axis.plot(x, mean, **style, markerfacecolor='white', zorder=3)
    if band:
        axis.fill_between(x, low, high, color=style['color'], alpha=.12, linewidth=0, zorder=2)
    return mean, low, high


def dot_interval(axis, positions, records, style, horizontal=False, offset=0):
    mean, low, high = arrays(records)
    error = np.maximum(np.stack((mean-low, high-mean)), 0)
    kwargs = dict(fmt=style['marker'], color=style['color'], label=style.get('label'),
                  markerfacecolor='white', capsize=2.5, elinewidth=1.05, zorder=3)
    if horizontal:
        axis.errorbar(mean, np.asarray(positions)+offset, xerr=error, **kwargs)
    else:
        axis.errorbar(np.asarray(positions)+offset, mean, yerr=error, **kwargs)
    return mean, low, high


def legend(fig, axis, columns, y=.965):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.53, y), ncol=columns,
               columnspacing=1.3, borderaxespad=0)


def text_audit(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    texts = []
    artists = list(fig.texts)
    for axis in fig.axes:
        artists.extend(axis.texts)
        if axis.axison:
            artists.extend([axis.xaxis.label, axis.yaxis.label,
                            axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text(), axis.title])
            # Matplotlib stores locator ticks outside the visible limits too.
            # Audit the same tick list the renderer actually draws.
            for coordinate_axis in [axis.xaxis, axis.yaxis]:
                for tick in coordinate_axis._update_ticks():
                    artists.extend([tick.label1, tick.label2])
        if axis.get_legend() is not None:
            artists.extend(axis.get_legend().get_texts())
    for item in fig.legends:
        artists.extend(item.get_texts())
    for artist in dict.fromkeys(artists):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        bbox = Text.get_window_extent(artist, renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        texts.append(dict(text=artist.get_text(), font_size_pt=artist.get_fontsize(),
                          bbox=[bbox.x0/width, bbox.y0/height, bbox.x1/width, bbox.y1/height],
                          gid=artist.get_gid()))
    clipped = [entry for entry in texts if min(entry['bbox'][:2]) < -.002
               or max(entry['bbox'][2:]) > 1.002]
    small = [entry for entry in texts if entry['font_size_pt'] < 8]
    overlaps = []
    for i, first in enumerate(texts):
        a = first['bbox']
        for second in texts[i+1:]:
            b = second['bbox']
            dx = min(a[2], b[2]) - max(a[0], b[0])
            dy = min(a[3], b[3]) - max(a[1], b[1])
            if dx > .001 and dy > .001:
                overlaps.append([first['text'], second['text']])
    outside_containers = []
    for rectangle, contents in getattr(fig, '_publication_containers', []):
        outer = rectangle.get_window_extent(renderer)
        for artist in contents:
            inner = Text.get_window_extent(artist, renderer)
            if inner.x0 < outer.x0+1 or inner.y0 < outer.y0+1 or inner.x1 > outer.x1-1 or inner.y1 > outer.y1-1:
                outside_containers.append(artist.get_text())
    return dict(status='passed' if not (clipped or small or overlaps or outside_containers) else 'needs_review',
                text_elements=texts, clipped=clipped, small_fonts=small, text_overlaps=overlaps,
                text_outside_containers=outside_containers)


def save(fig, name, output, records=None, note=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit = text_audit(fig)
    for extension in ('pdf', 'svg', 'png'):
        kwargs = dict(dpi=600) if extension == 'png' else {}
        if extension == 'pdf':
            kwargs['metadata'] = {'Creator': 'PoW publication figure scripts', 'CreationDate': None, 'ModDate': None}
        elif extension == 'svg':
            kwargs['metadata'] = {'Date': None}
        fig.savefig(output / f'{name}.{extension}', **kwargs)
    # EPS has no alpha channel. Composite interval bands on white explicitly.
    restored = []
    for axis in fig.axes:
        for collection in axis.collections:
            alpha = collection.get_alpha()
            if alpha is not None and alpha < 1:
                colors = collection.get_facecolors().copy()
                restored.append((collection, alpha, colors))
                opaque = colors.copy()
                opaque[:, :3] = 1 - alpha * (1 - opaque[:, :3])
                opaque[:, 3] = 1
                collection.set_facecolors(opaque)
                collection.set_alpha(1)
    fig.savefig(output / f'{name}.eps')
    for collection, alpha, colors in restored:
        collection.set_alpha(alpha)
        collection.set_facecolors(colors)
    axes = [dict(bounds=list(axis.get_position().bounds), xlim=list(axis.get_xlim()),
                 ylim=list(axis.get_ylim()), xscale=axis.get_xscale(), yscale=axis.get_yscale())
            for axis in fig.axes]
    source_paths = {str(row.get('_source', row.get('source'))) for row in (records or [])
                    if row.get('_source', row.get('source'))}
    source_hashes = {source: sha256((ROOT / source).read_bytes()).hexdigest()
                     for source in sorted(source_paths)}
    record = dict(figure=name, width_mm=fig.get_figwidth()*25.4,
                  height_mm=fig.get_figheight()*25.4, font='Liberation Sans',
                  font_size_pt=9, records=records or [], note=note, axes=axes,
                  uncertainty=('No statistical intervals: specified conceptual mechanism' if not records
                      else 'No statistical intervals: descriptive empirical observations' if name == 'fig1_data'
                      else '95% intervals copied from frozen summaries; panel d has descriptive HHI means and eligible counts only' if name == 'figS1_cost_diagnostics'
                      else '95% bootstrap intervals copied from frozen summary tables; no plotting resampling'),
                  text_layout=audit, export_formats=['pdf', 'svg', 'eps', 'png'], png_dpi=600,
                  source_sha256=source_hashes,
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (output / f'{name}.data.json').write_text(json.dumps(record, indent=2) + '\n')
    if audit['status'] != 'passed':
        print(json.dumps(dict(figure=name, clipped=len(audit['clipped']), small_fonts=len(audit['small_fonts']),
                              text_overlaps=audit['text_overlaps'])))
    plt.close(fig)
