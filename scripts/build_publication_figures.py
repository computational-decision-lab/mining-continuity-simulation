#!/usr/bin/env python3
"""Audit and catalogue the figure set without recomputing scientific results."""
import csv
from hashlib import sha256
import html
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'publication_figures'
ORDER = ['fig0_framework', 'fig1_data', 'fig2_core', 'fig4_interactions',
         'fig3_feedback', 'fig6_learning', 'figS1_cost_diagnostics',
         'figS2_composition', 'fig5_strategies', 'figS3_deviations',
         'figS4_mechanism_factorial']
ALT = {
 'fig0_framework': 'Operators choose operation each minute and readiness daily. Active capacity determines block intensity; block service and external demand change the fee queue. Observed fees and retargeted difficulty feed back to operators. External demand is marked separately.',
 'fig1_data': 'Historical daily fee marks and empirical cumulative distributions for chronological calibration, validation and test samples. Later fees have a lower scale; both fee axes use logarithmic scales.',
 'fig2_core': 'Active capacity and conditional active HHI across subsidy ratios and three mean-preserving cost ratios. At half subsidy, capacity rises from 11.8% to 40.5% and HHI from 0.225 to 0.682 between homogeneous and cost-ratio-three scenarios.',
 'fig4_interactions': 'Three panels show the paired interaction D minus B minus C plus A for capacity, conditional HHI and normalized net profit. Capacity interaction is positive while concentration and profit interactions have different signs and scales.',
 'fig3_feedback': 'Horizontal means and path-bootstrap intervals compare active capacity and profit in four external-fee or queue worlds with fixed or retargeted difficulty. Row colors and markers encode the same world in both panels.',
 'fig6_learning': 'Selected threshold and PPO means with training-root bootstrap intervals for six scenarios. Profit and capacity are shown separately; thresholds generally earn more on the later-fee test input.',
 'figS1_cost_diagnostics': 'Calibration paired capacity and conditional-HHI changes retain the cost-dispersion trade-off under four cost assignments. Later-fee capacity remains small. Later-fee HHI is descriptive: eligible counts are 2 of 30, 2 of 30 and 23 of 30.',
 'figS2_composition': 'Declining subsidy and fixed pre-response reward-matching scenarios differ in active capacity and realized fee share. Matching is imposed on potential inflow before participation responds.',
 'fig5_strategies': 'Calibration-path normalized profit and active capacity for continuous operation, instant threshold, cost-aware threshold and withdrawal. Profit includes a zero line; capacity intervals accompany means.',
 'figS3_deviations': 'Validation-selected unilateral gains with bootstrap intervals across ten training-root bundles. Positive gains diagnose instability among searched responses; quarter-subsidy uncertainty includes zero.',
 'figS4_mechanism_factorial': 'Spread-three minus homogeneous paired contrasts across four feedback worlds. Panels show total capacity, positive-activity time, conditional capacity, and conditional HHI; the conditional-capacity panel includes selection and composition, and HHI eligibility is reported separately.',
}

def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same_value(left, right):
    """Compare JSON-native numbers with CSV strings without weakening labels."""
    if str(left) == str(right):
        return True
    try:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError):
        return False


def group(text, token):
    start = text.index(token)+len(token)
    depth = 1
    for end in range(start, len(text)):
        if text[end] == '{': depth += 1
        elif text[end] == '}':
            depth -= 1
            if depth == 0: return text[start:end]
    raise ValueError('Unbalanced '+token)


def captions():
    found = {}
    for stem, prefix in [('main', ''), ('supplement', 'S')]:
        source = (ROOT/'paper'/f'{stem}.tex').read_text()
        for i, block in enumerate(re.findall(r'\\begin\{figure\}.*?\\end\{figure\}', source, re.S), 1):
            name = re.search(r'\\includegraphics\[[^]]*\]\{([^}]+)\.pdf\}', block).group(1)
            found[name] = dict(number='Figure '+prefix+str(i), document=stem,
                               caption_tex=group(block, r'\caption{'))
    return found


def main():
    OUT.mkdir(exist_ok=True)
    cap = captions()
    table_cache = {}
    figures = []
    numerical_records = 0
    for name in ORDER:
        source = ROOT/'paper'/f'{name}.data.json'
        item = json.loads(source.read_text())
        assert item['text_layout']['status'] == 'passed', name
        assert abs(item['width_mm']-130.745) < .03, name
        assert min(t['font_size_pt'] for t in item['text_layout']['text_elements']) >= 8, name
        for rel, expected in item['source_sha256'].items():
            assert digest(ROOT/rel) == expected, rel
        for row in item['records']:
            if '_source' not in row: continue
            rel = row['_source']
            if rel not in table_cache:
                path = ROOT/rel
                loaded = (list(csv.DictReader(path.open())) if path.suffix == '.csv'
                          else json.loads(path.read_text()))
                if isinstance(loaded, dict):
                    loaded = [dict(value, world=world, metric=metric)
                              for world, metrics in loaded.items()
                              for metric, value in metrics.items()]
                table_cache[rel] = loaded
            clean = {k:v for k,v in row.items() if k != '_source'}
            assert any(all(k in candidate and same_value(v, candidate[k])
                           for k, v in clean.items()) for candidate in table_cache[rel]), (name, clean)
            if 'ci_low' in row and row['ci_low'] not in ('', None):
                assert float(row['ci_low']) <= float(row['mean']) <= float(row['ci_high']), name
            numerical_records += 1
        fonts = subprocess.check_output(['pdffonts', str(ROOT/'paper'/f'{name}.pdf')], text=True)
        font_lines = fonts.splitlines()[2:]
        assert font_lines, name
        assert all(re.search(r'\s+yes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$', line)
                   for line in font_lines), fonts
        dimensions = subprocess.check_output(['pdfinfo', str(ROOT/'paper'/f'{name}.pdf')], text=True)
        actual_width = float(re.search(r'Page size:\s+([\d.]+)', dimensions).group(1))
        assert abs(actual_width-item['width_mm']/25.4*72) < .02, name
        exports = {f'paper/{name}.{ext}':digest(ROOT/'paper'/f'{name}.{ext}')
                   for ext in ['pdf','svg','eps','png','data.json']}
        figures.append(dict(name=name, **cap[name], alt_text=ALT[name],
            width_mm=item['width_mm'], height_mm=item['height_mm'],
            scientific_source_hashes=item['source_sha256'], uncertainty=item['uncertainty'],
            note=item['note'], text_layout_status='passed', vector_fonts_embedded=True,
            exports=exports, layout_detail=f'paper/{name}.data.json'))
    report = dict(status='passed', figures=len(figures), numerical_records_verified=numerical_records,
                  checks=['Frozen numerical records and source hashes', 'Text overlap and clipping',
                          'Minimum font size at manuscript width', 'Schematic text inside boxes',
                          'PDF embedded fonts and physical widths', 'Panel/caption and source mapping'],
                  limitation='Mechanical checks plus recorded visual inspection; no new scientific validation or experiments')
    (OUT/'FIGURE_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    (OUT/'FIGURE_MANIFEST.json').write_text(json.dumps(figures,indent=2)+'\n')
    caption_text = '# Figure captions and alternative text\n\n'
    body = ''
    for f in figures:
        caption_text += f"## {f['number']} — {f['name']}\n\nLaTeX caption: {f['caption_tex']}\n\nAlternative text: {f['alt_text']}\n\nSource: {', '.join(f['scientific_source_hashes']) or 'Specified conceptual model'}\n\n"
        body += f"<article><h2>{html.escape(f['number'])}</h2><img src='../paper/{f['name']}.svg' alt='{html.escape(f['alt_text'],quote=True)}'><p>{html.escape(f['alt_text'])}</p></article>\n"
    (OUT/'CAPTIONS_AND_ALT_TEXT.md').write_text(caption_text)
    (OUT/'gallery.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>PoW publication figures</title><style>body{font:16px/1.5 Arial,sans-serif;color:#20252b;max-width:850px;margin:40px auto;padding:0 24px}article{border-top:1px solid #ccd2d8;padding:24px 0}img{display:block;width:100%;max-width:620px}p{max-width:72ch}</style><h1>Publication figure catalogue</h1>'+body+'</html>')
    atlas = OUT/'Figure_Atlas.pdf'
    subprocess.run(['pdfunite']+[str(ROOT/'paper'/f'{n}.pdf') for n in ORDER]+[str(atlas)],check=True)
    files = set()
    for f in figures:
        files.update(Path(p) for p in f['exports'])
        files.update(Path(p) for p in f['scientific_source_hashes'])
    files.update(Path('scripts')/name for name in ['plot_study.py','plot_paper_extensions.py','figure_style.py','build_publication_figures.py'])
    files.update(p.relative_to(ROOT) for p in (ROOT/'paper/styles').rglob('*') if p.is_file())
    files.update(p.relative_to(ROOT) for p in OUT.iterdir() if p.is_file() and p.suffix != '.zip')
    files.update(Path(p) for p in ['requirements-publication-figures.txt','requirements-reference-figures.txt','FIGURE_DESIGN.md','DATA_LICENSE.md','THIRD_PARTY_NOTICES.md'])
    with zipfile.ZipFile(OUT/'Publication_Figures.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for rel in sorted(files): z.write(ROOT/rel,'pow_publication_figures/'+str(rel))
    with zipfile.ZipFile(OUT/'Publication_Figures.zip') as z:
        assert z.testzip() is None
    print(json.dumps(report))


if __name__ == '__main__': main()
