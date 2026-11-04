"""Frozen, resumable experiment design; no selection on final test outcomes."""
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import json
import time
import numpy as np
from .calibration import empirical_path, load_snapshot
from .simulator import StudyConfig, run

SUBSIDIES=(1.,.75,.5,.25,.125,0.)
SPREADS=(1.,1.5,3.)
WORLDS={'A':(False,False),'B':(True,False),'C':(False,True),'D':(True,True)}


def configuration_id(config, family, policy, split):
    return sha256(json.dumps(dict(config=asdict(config),family=family,policy=policy,split=split),
                             sort_keys=True).encode()).hexdigest()[:16]


def design():
    """Economic scenario priors are explicit; only the fee inputs use data."""
    jobs=[]
    def add(c,family,label='amortized',split='calibration'):
        kinds={'always':[0]*5,'instant':[1]*5,'amortized':[2]*5,'idle':[4]*5}[label]
        jobs.append(dict(config=asdict(c),family=family,policy=label,split=split,kinds=kinds,
                         config_id=configuration_id(c,family,label,split)))
    base=StudyConfig()
    for spread in SPREADS:
        for s in SUBSIDIES:
            for world,(timing,exits) in WORLDS.items():
                c=replace(base,subsidy_s=s,cost_spread=spread,allow_timing=timing,allow_exit=exits)
                add(c,'core_'+world)
            c=replace(base,subsidy_s=s,cost_spread=spread)
            for label in ('always','instant','idle'):add(c,'strategies',label)
            add(c,'heldout',split='test')
    # Replication of economically central contrasts, one assumption at a time.
    for s in (1.,.5,0.):
        b=replace(base,subsidy_s=s)
        for order in ('descending','random','equal_size'):
            add(replace(b,cost_order=order),'cost_order')
        for mean in (.5,1.1):add(replace(b,cost_ratio=mean),'cost_mean')
        for timing in (5,):
            add(replace(b,decision_minutes=timing,observation_lag_minutes=timing),'clock')
        add(replace(b,observation_lag_minutes=60),'information')
        for expiry in (1,7):add(replace(b,expiry_days=expiry),'expiry')
        for rho in (.5,1.1):add(replace(b,rho=rho),'workload')
        for block in (7,28):add(b,'bootstrap_'+str(block))
        for switch,entry in ((0.,0.),(10.,24.)):
            add(replace(b,switch_minutes=switch,reentry_hours=entry),'transitions')
        for horizon in (.25,4.,24.):add(replace(b,threshold_hours=horizon),'amortization')
        for horizon in (6.,72.):add(replace(b,participation_horizon_hours=horizon),'participation_horizon')
        add(replace(b,warmup_days=56,evaluation_days=280),'long_horizon')
        for endogenous,adjust in ((False,False),(False,True),(True,False)):
            add(replace(b,endogenous_fees=endogenous,adjust_difficulty=adjust),'feedback')
        for smooth,floor in ((16,0.),(1,.25)):
            add(replace(b,smoothing_blocks=smooth,subsidy_floor_s=floor),'policy')
    # Mean-matched composition experiments: match before behavioral treatment
    # to a full-participation, fixed-D producer on separate calibration paths.
    for s in SUBSIDIES:
        for setting in ('matched_endogenous','matched_fixed'):
            add(replace(base,subsidy_s=s,adjust_difficulty=setting!='matched_fixed'),setting)
    # Finite subsidy path; equally long down/up plateaus, same final endpoint.
    for switch in (0.,2.):
        add(replace(base,warmup_days=0,evaluation_days=280,switch_minutes=switch,
                    reentry_hours=0. if switch==0 else 2.),'path_down_up')
    return jobs


def matched_fee_factors(calibration_loads, mean_fee):
    """Separate reference paths, no post-treatment income matching."""
    c=StudyConfig(allow_exit=False,allow_timing=False,adjust_difficulty=False)
    means=[]
    for j in range(10):
        f=empirical_path(calibration_loads,168,710000+j)
        r=run(c,f,mean_fee,720000+j,[0]*5)['summary']
        means.append(r['gross_fee_receipts_btc']/r['blocks'])
    fee=float(np.mean(means))
    factors={str(s): (fee+3.125*(1-s))/fee for s in SUBSIDIES}
    return dict(reference_fee_per_block_btc=fee,reference_subsidy_btc=3.125,
                factors=factors,reference_paths=10,
                interpretation='fixed full-participation reference, calibrated before treatment')


def execute_job(job, snapshot, matched, output):
    rows,loads,splits,manifest=load_snapshot(snapshot)
    mu=float(loads[splits['calibration']].mean())
    config=StudyConfig(**job['config']);rep=job['replicate']
    if config.cost_order=='random':config=replace(config,cost_permutation_seed=400000+rep)
    block=int(job['family'].split('_')[1]) if job['family'].startswith('bootstrap_') else 14
    seed=100000+rep if job['split']=='calibration' else 200000+rep
    fee_path=empirical_path(loads[splits[job['split']]],config.warmup_days+config.evaluation_days,seed,block)
    if job['family'].startswith('matched_'):
        fee_path*=matched['factors'][str(config.subsidy_s)]
    subsidy_path=None
    if job['family']=='path_down_up':
        levels=[1.,.5,.25,0.,.25,.5,1.]
        subsidy_path=np.repeat(np.array(levels)*3.125,40)
    start=time.perf_counter()
    result=run(config,fee_path,mu,300000+rep,job['kinds'],subsidy_path=subsidy_path)
    elapsed=time.perf_counter()-start
    name=job['run_id']
    directory=Path(output)/'trajectories';directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/(name+'.npz'),fee_path=fee_path,trace=result['trace'],ledger=result['ledger'])
    return dict(run_id=name,config_id=job['config_id'],family=job['family'],policy=job['policy'],
                split=job['split'],replicate=rep,demand_seed=seed,block_seed=300000+rep,
                elapsed_seconds=elapsed,fee_path_sha256=sha256(fee_path.tobytes()).hexdigest(),
                config=asdict(config),summary=result['summary'],miners=result['miners'])


def summarize(values,seed=999,repeats=2000):
    values=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    if len(values)==0:return dict(n=0,mean=None,median=None,se=None,ci_low=None,ci_high=None)
    rng=np.random.default_rng(seed)
    samples=values[rng.integers(0,len(values),(repeats,len(values)))].mean(axis=1)
    return dict(n=len(values),mean=float(values.mean()),median=float(np.median(values)),
                se=float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None,
                ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)))
