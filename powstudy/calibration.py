"""Chronological public-data splits and bounded empirical scenario sampling."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import numpy as np


def load_snapshot(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    path=directory/'btc_daily.csv'
    if sha256(path.read_bytes()).hexdigest()!=manifest['normalized_sha256']:
        raise ValueError('Data snapshot hash mismatch')
    rows=list(csv.DictReader(path.open()))
    counts=np.array([float(r['BlkCnt']) for r in rows])
    if np.any(counts<=0):
        raise ValueError('Positive block counts required in this snapshot')
    # Potential fee inflow at a 144-block/day reference service rate.
    loads=np.array([float(r['FeeTotNtv'])/144.0 for r in rows])
    n=len(rows); first=int(.6*n); second=int(.8*n)
    return rows, loads, {'calibration':np.arange(first), 'validation':np.arange(first,second),
                         'test':np.arange(second,n)}, manifest


def moments(values):
    values=np.asarray(values,dtype=float)
    return dict(n=len(values), mean=float(values.mean()), sd=float(values.std()),
                p10=float(np.quantile(values,.1)), median=float(np.median(values)),
                p90=float(np.quantile(values,.9)), p99=float(np.quantile(values,.99)),
                lag1=float(np.corrcoef(values[:-1],values[1:])[0,1]))


def empirical_path(values, days, seed, block_days=14):
    """Moving-block bootstrap from one specified split; no fitted tail model."""
    values=np.asarray(values,dtype=float)
    if len(values)<block_days or days<1:
        raise ValueError('Insufficient data or invalid requested horizon')
    rng=np.random.default_rng(seed)
    result=[]
    while len(result)<days:
        start=int(rng.integers(0,len(values)-block_days+1))
        result.extend(values[start:start+block_days])
    return np.asarray(result[:days],dtype=float)


def write_calibration(directory, output):
    rows,loads,splits,source=load_snapshot(directory)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    records=[]
    for name,indices in splits.items():
        for index in indices:
            records.append(dict(date=rows[index]['date'], split=name,
                                fee_load_btc_per_target_interval=float(loads[index])))
    with (output/'splits.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    payload=dict(source_sha256=source['normalized_sha256'], source_directory=str(directory),
                 fee_variable='daily total fees / 144; potential fee workload per target interval',
                 split_boundaries={name:dict(first_date=rows[int(i[0])]['date'],
                                           last_date=rows[int(i[-1])]['date'], **moments(loads[i]))
                                   for name,i in splits.items()},
                 reference_subsidy_btc=3.125, daily_target_blocks=144,
                 bootstrap_block_days=14,
                 identification='fee inflow level, finite empirical support and daily dependence',
                 unidentified=['transaction arrival workload','bid heterogeneity','expiry',
                               'cost mean and dispersion','transition costs','actual miner actions'])
    (output/'calibration.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload
