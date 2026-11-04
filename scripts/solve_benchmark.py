#!/usr/bin/env python3
"""Exact-policy enumeration independently verifies the two-state Bellman benchmark."""
from dataclasses import asdict
import json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference_model.mdp import OperatingModel,solve,enumerate_policies

def main():
    rows=[]
    for cost in (1.,1.2):
        for switching in (0.,.2,2.,5.):
            model=OperatingModel(fees=(.6,1.6),transition=((.9,.1),(.2,.8)),subsidy=0.,
                                 hashrate=1.,unit_cost=cost,on_switch_cost=switching,
                                 off_switch_cost=.25*switching,beta=math.exp(-math.log(2)/48))
            solution=solve(model)
            alternatives=list(enumerate_policies(model))
            envelope=tuple(max(v[i] for _,v in alternatives) for i in range(4))
            error=max(abs(a-b) for a,b in zip(solution.values,envelope))
            assert error<1e-8
            rows.append(dict(model=asdict(model),solution=asdict(solution),enumeration_error=error))
    out=Path('results/theory_20261013');out.mkdir(parents=True,exist_ok=True)
    report=dict(status='passed',configurations=rows,state_order=['low/off','low/on','high/off','high/on'],
                interpretation='fixed-reward single-agent benchmark, not the full-game equilibrium')
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
