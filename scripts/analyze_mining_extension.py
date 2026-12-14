"""Generate extended sorting/continuity tables from verified retained paths."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_mechanism_decomposition import bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'results/mining_trace_extension_20261104',
                        help='directory containing retained extension runs and verification')
    source = parser.parse_args().source
    check=json.loads((source/'verification.json').read_text());assert check['status']=='passed'
    rows=[json.loads(x) for x in (source/'runs.jsonl').read_text().splitlines()]
    groups={}
    for r in rows:
        c=r['config']
        if c['endogenous_fees'] and c['adjust_difficulty']:
            groups.setdefault((c['cost_order'],c['cost_spread']),[]).append(r)
    for v in groups.values():v.sort(key=lambda r:r['replicate']);assert len(v)==80
    old=[json.loads(x) for x in (ROOT/'results/cost_robustness_review_20261013/runs.jsonl').read_text().splitlines()]
    old += [json.loads(x) for x in (ROOT/'results/ce_final_20261013/runs.jsonl').read_text().splitlines()
            if json.loads(x)['family']=='core_D']
    matches=0
    for r in old:
        c=r['config'];key=(c['cost_order'],c['cost_spread'])
        if c['subsidy_s']!=.5 or key not in groups:continue
        actual=groups[key][r['replicate']]
        assert r['summary']==actual['summary'] and r['miners']==actual['miners']
        matches+=1
    def vector(group,metric):
        vals=[r['summary'][metric] for r in group]
        return np.array([np.nan if x is None else x for x in vals])
    cells=[];contrasts=[]
    order=[('ascending',1.),('ascending',1.5),('ascending',3.),('descending',3.),('equal_size',1.),('equal_size',3.)]
    names=['Original, 1.0','Original, 1.5','Original, 3.0','Reversed, 3.0','Equal, 1.0','Equal, 3.0']
    for key,label in zip(order,names):
        g=groups[key];hh=vector(g,'active_hhi')
        cells.append(dict(order=key[0],spread=key[1],label=label,
            active_hashrate=float(vector(g,'active_hashrate').mean()),
            positive_share=float(1-vector(g,'zero_hashrate_share').mean()),
            active_hhi=float(np.nanmean(hh)),hhi_n=int(np.isfinite(hh).sum()),
            longest_no_block_days=float(vector(g,'longest_no_block_hours').mean()/24)))
    for key in [('ascending',1.5),('ascending',3.),('descending',3.),('equal_size',3.)]:
        reference=('equal_size',1.) if key[0]=='equal_size' else ('ascending',1.)
        metrics={}
        for name in ['active_hashrate','zero_hashrate_share','active_hhi','longest_no_block_hours']:
            a,b=vector(groups[key],name),vector(groups[reference],name)
            use=np.isfinite(a)&np.isfinite(b);x=(a-b)[use]
            target=name
            if name=='zero_hashrate_share':x=-x;target='positive_share'
            if name=='longest_no_block_hours':x=x/24;target='longest_no_block_days'
            metrics[target]=bootstrap(x,20261104)
        contrasts.append(dict(order=key[0],spread=key[1],reference=list(reference),metrics=metrics))
    analysis=dict(cells=cells,contrasts=contrasts,old_30_path_matches=matches,
         repeated_unit='80 paired fee/hazard paths; HHI restricted to common-active pairs',
         longest_spell='mean of pathwise longest observed no-block intervals, including evaluation-window boundaries, in days')
    (source/'summary.json').write_text(json.dumps(analysis,indent=2)+'\n')
    out=ROOT/'paper/generated'
    table=[]
    for r in cells:
        table.append(f"{r['label']} & {r['active_hashrate']:.3f} & {r['positive_share']:.3f} & {r['active_hhi']:.3f} & {r['longest_no_block_days']:.1f} \\\\")
    (out/'mining_extension_rows.tex').write_text('\n'.join(table)+'\n\\bottomrule\n')
    macros={}
    for row in cells:
        prefix={('ascending',1.):'Base',('ascending',1.5):'Moderate',('ascending',3.):'Wide',
                ('descending',3.):'Reverse',('equal_size',1.):'EqualBase',('equal_size',3.):'EqualWide'}[(row['order'],row['spread'])]
        for field,suffix in [('active_hashrate','H'),('positive_share','P'),('active_hhi','HHI'),('longest_no_block_days','Gap')]:
            macros['Ext'+prefix+suffix]=f"{row[field]:.3f}" if suffix!='Gap' else f"{row[field]:.1f}"
    for c in contrasts:
        prefix={('ascending',1.5):'Moderate',('ascending',3.):'Wide',('descending',3.):'Reverse',('equal_size',3.):'Equal'}[(c['order'],c['spread'])]
        for name,suffix in [('active_hashrate','H'),('positive_share','P'),('longest_no_block_days','Gap')]:
            v=c['metrics'][name]
            macros['Ext'+prefix+suffix+'Contrast']=f"{v['mean']:.3f}"
            macros['Ext'+prefix+suffix+'CI']=f"[{v['ci_low']:.3f},{v['ci_high']:.3f}]"
    (out/'mining_extension_numbers.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()))
    print(json.dumps(analysis,indent=2))


if __name__=='__main__':main()
