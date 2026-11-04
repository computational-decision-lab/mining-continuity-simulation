"""Event simulator with minute decisions and a fluid transaction-workload queue.

Daily bid cohorts are a transparent aggregate approximation: each block has one
unit of workload capacity; workload arrives continuously at rate rho per target
interval. Cohort fee density is external. Queue service and collected fees are
endogenous. Cohorts expire at a stated calendar deadline. All money is BTC at
a fixed exchange-rate normalization; fees alone are constrained by public data.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
from numba import njit


@dataclass(frozen=True)
class StudyConfig:
    decision_minutes: int=1
    warmup_days: int=28
    evaluation_days: int=140
    retarget_blocks: int=2016
    participation_days: int=1
    rho: float=.9
    expiry_days: int=3
    subsidy_btc: float=3.125
    subsidy_s: float=1.0
    cost_ratio: float=.8
    cost_spread: float=1.5
    cost_order: str='ascending'
    cost_permutation_seed: int=0
    allow_timing: bool=True
    allow_exit: bool=True
    adjust_difficulty: bool=True
    endogenous_fees: bool=True
    switch_minutes: float=2.0
    reentry_hours: float=2.0
    threshold_hours: float=1.0
    participation_horizon_hours: float=24.0
    threshold_fee_fraction: float=1.0
    smoothing_blocks: int=1
    subsidy_floor_s: float=0.0
    observation_lag_minutes: int=1

    def validate(self):
        if self.decision_minutes<1 or 1440%self.decision_minutes:
            raise ValueError('Decision minutes must divide a day')
        if self.warmup_days<0 or self.evaluation_days<1 or self.expiry_days<1:
            raise ValueError('Invalid calendar durations')
        if self.retarget_blocks<1 or self.participation_days<1 or self.rho<=0 or self.cost_spread<1:
            raise ValueError('Invalid scale or difficulty period')
        if self.observation_lag_minutes<self.decision_minutes:
            raise ValueError('Hashrate information requires at least one tick of lag')
        if self.smoothing_blocks<1 or self.cost_order not in ('ascending','descending','random','equal_size'):
            raise ValueError('Invalid smoothing or cost assignment')
        for v in asdict(self).values():
            if isinstance(v,float) and (not math.isfinite(v) or v<0):
                raise ValueError('Numeric configuration must be finite/nonnegative')


def miner_parameters(config, reference_mean_fee, transition_cost_basis='unit_cost'):
    config.validate()
    h=np.array([.30,.25,.20,.15,.10])
    if config.cost_order=='equal_size':h[:]=.2
    ranks=config.cost_spread**np.linspace(0,1,5)
    if config.cost_order=='descending':ranks=ranks[::-1].copy()
    if config.cost_order=='random':np.random.default_rng(config.cost_permutation_seed).shuffle(ranks)
    mean_cost=config.cost_ratio*(config.subsidy_btc+reference_mean_fee)
    cost=ranks*mean_cost/np.dot(h,ranks)
    if transition_cost_basis not in ('unit_cost', 'mean_cost'):
        raise ValueError('transition_cost_basis must be unit_cost or mean_cost')
    transition_cost = cost if transition_cost_basis == 'unit_cost' else np.full(5, mean_cost)
    # columns: capacity, unit variable cost, ownership, readiness, extra running,
    # operating-on cost, operating-off cost, entry, exit.
    miners=np.zeros((5,9));miners[:,0]=h;miners[:,1]=cost
    miners[:,2]=.01*mean_cost*h;miners[:,3]=.005*mean_cost*h;miners[:,4]=.01*mean_cost*h
    miners[:,5]=transition_cost*h*config.switch_minutes/10;miners[:,6]=.25*miners[:,5]
    miners[:,7]=transition_cost*h*config.reentry_hours*6;miners[:,8]=.1*miners[:,7]
    return miners


@njit(cache=True)
def _candidate_fee(queue, bids):
    remaining=1.0;fee=0.0
    taken=np.zeros(len(queue),np.bool_)
    for _ in range(len(queue)):
        best=-1;bid=-1.0
        for slot in range(len(queue)):
            if queue[slot]>1e-12 and not taken[slot] and bids[slot]>bid:
                bid=bids[slot];best=slot
        if best<0:break
        mass=min(remaining,queue[best]);fee+=mass*bids[best]
        remaining-=mass;taken[best]=True
        if remaining<=1e-12:break
    return fee


@njit(cache=True)
def _features(i,t,fee,ease,queue_mass,oldest,epoch_blocks,epoch_start,previous_h,
              committed,running,miners,subsidy,participation_due,out):
    cost=miners[i,1]
    margin=ease*(subsidy+fee)-cost-miners[i,4]/miners[i,0]
    out[0]=subsidy/3.125
    out[1]=math.log1p(fee)/2
    out[2]=math.log1p(queue_mass)/8
    out[3]=min(oldest/432,4)
    out[4]=math.log(max(ease,1e-8))
    out[5]=previous_h
    out[6]=1.0 if committed[i] else 0.0
    out[7]=1.0 if running[i] else 0.0
    out[8]=1.0 if participation_due else 0.0
    out[9]=cost/3.125;out[10]=miners[i,0];out[11]=margin/3.125
    out[12]=min(epoch_blocks/2016,2);out[13]=min((t-epoch_start)/2016,4)


@njit(cache=True)
def _linear(matrix, vector, bias, out):
    """Small explicit matrix-vector multiply for the Numba reference kernel.

    Keeping this operation as loops avoids an implicit BLAS/SciPy dependency
    in the isolated reproducibility environment.  The actor is only a tiny
    MLP, so the explicit implementation is also easier to audit.
    """
    for row in range(matrix.shape[0]):
        value = bias[row]
        for col in range(matrix.shape[1]):
            value += matrix[row, col] * vector[col]
        out[row] = value


@njit(cache=True)
def _actor(features,w1,b1,w2,b2,w3,b3,mask,draw,stochastic):
    hidden1=np.empty(w1.shape[0])
    hidden2=np.empty(w2.shape[0])
    logits=np.empty(w3.shape[0])
    _linear(w1,features,b1,hidden1)
    for j in range(hidden1.shape[0]):
        hidden1[j]=math.tanh(hidden1[j])
    _linear(w2,hidden1,b2,hidden2)
    for j in range(hidden2.shape[0]):
        hidden2[j]=math.tanh(hidden2[j])
    _linear(w3,hidden2,b3,logits)
    highest=-1e100
    for a in range(3):
        if mask[a] and logits[a]>highest:highest=logits[a]
    total=0.0;prob=np.zeros(3)
    for a in range(3):
        if mask[a]:prob[a]=math.exp(logits[a]-highest);total+=prob[a]
    prob/=total
    action=0;best=-1.0;cum=0.0
    if stochastic:
        for a in range(3):
            cum+=prob[a]
            if draw<cum:action=a;break
    else:
        for a in range(3):
            if mask[a] and prob[a]>best:best=prob[a];action=a
    return action,math.log(max(prob[action],1e-300))


@njit(cache=True)
def _kernel(fee_loads,external_fees,subsidy_path,miners,params,hazards,winners,policy_draws,
            kinds,focal,w1,b1,w2,b2,w3,b3,stochastic,collect,collect_ledger):
    # Time unit = 10 minutes, target intensity at full installed H and D=1 is 1.
    dt=params[0];warm=params[1];retarget=int(params[2]);participation=params[3]
    rho=params[4];expiry=int(params[5]);timing=params[6]>0;exits=params[7]>0
    adjust=params[8]>0;endogenous=params[9]>0;amort=params[10];smooth=int(params[11])
    lag=int(params[12]);ticks=len(policy_draws);days=len(fee_loads)
    forecast_fraction=params[13];participation_horizon=params[14]
    cohort_count=expiry+1
    queue=np.zeros(cohort_count);bids=np.zeros(cohort_count)
    starts=np.zeros(cohort_count);birth=np.full(cohort_count,-999)
    committed=np.ones(5,np.bool_);running=np.ones(5,np.bool_)
    ledger=np.zeros((5,9)) # subsidy, fees, variable, ownership, ready, run, switch, entry, exit
    operation=np.zeros(5);entries=np.zeros(5);departures=np.zeros(5);switches=np.zeros(5)
    blocks=np.zeros(5);stats=np.zeros(18)
    trace=np.zeros((days,6)) # H time integral, HHI integral, nonzero duration, blocks, fees, expired fees
    features=np.zeros((ticks,14)) if collect else np.zeros((1,14))
    actions=np.zeros(ticks,np.int64) if collect else np.zeros(1,np.int64)
    logprobs=np.zeros(ticks) if collect else np.zeros(1)
    rewards=np.zeros(ticks) if collect else np.zeros(1)
    masks=np.zeros((ticks,3),np.bool_) if collect else np.zeros((1,3),np.bool_)
    # A compact, fixed-width event ledger is allocated only for audit runs.
    # Rows cover one decision per tick, one row per block, and one additional
    # row per retarget.  The extra factor is only paid by explicit audit runs.
    event_ledger=np.zeros((ticks+2*len(hazards),22)) if collect_ledger else np.zeros((1,22))
    ledger_count=0
    last_actions=np.zeros(5,np.int64)
    hash_history=np.ones(lag+1)
    pending_payments=np.zeros(smooth);pending_index=0;balance=0.0
    t=0.0;ease=1.0;epoch_start=0.0;epoch_blocks=0;events=0;hazard=hazards[0]
    last_block=warm;gap_sum=0.0;gap_sq=0.0;gap_max=0.0;gap_count=0
    arrived_fees=0.0;served_fees=0.0;expired_fees=0.0;served_mass=0.0;delay_integral=0.0
    measured_arrived=0.0;measured_served=0.0;measured_expired=0.0
    opening_queue=0.0;opening_balance=0.0
    low_spell=0.0;low_max=0.0
    cache_features=np.zeros(14)
    for tick in range(ticks):
        # Tick-based calendar avoids float drift across midnight or warmup.
        t=tick*dt
        day=min(int(t/144+1e-8),days-1)
        if tick==int(round(warm/dt)):
            opening_queue=(queue*bids).sum();opening_balance=balance
        due=(tick%int(round(participation/dt)))==0
        current_slot=day%cohort_count
        tick_arrived=0.0;tick_expired=0.0
        if birth[current_slot]!=day:
            for slot in range(cohort_count):
                if birth[slot]>=0 and birth[slot]+expiry<=day:
                    amount=queue[slot]*bids[slot]
                    expired_fees+=amount
                    trace[day,5]+=amount
                    if t>=warm:measured_expired+=amount
                    tick_expired+=amount
                    queue[slot]=0
            birth[current_slot]=day;queue[current_slot]=0.0
            bids[current_slot]=fee_loads[day]/rho;starts[current_slot]=t
        raw_fee=_candidate_fee(queue,bids) if endogenous else external_fees[day]
        # Public account balance changes the next-block fee opportunity.
        # Policies see the same expected next payment, including their current
        # deposit fraction, rather than being trained on unsmoothed rewards.
        fee=pending_payments[pending_index]+raw_fee/smooth
        total_queue=queue.sum();oldest=0.0
        for slot in range(cohort_count):
            if queue[slot]>1e-12:oldest=max(oldest,t-starts[slot])
        previous_h=hash_history[(tick-lag)%(lag+1)] if tick>=lag else 1.0
        before=0.0
        if collect:
            before=ledger[focal,0]+ledger[focal,1]-ledger[focal,2:].sum()
        subsidy=subsidy_path[day]
        for i in range(5):
            allowed=np.zeros(3,np.bool_)
            for a in range(3):
                new_c=a!=0
                if new_c!=committed[i] and (not due or not exits):continue
                if a==1 and not timing:continue
                allowed[a]=True
            if kinds[i]==0:
                a=2 if allowed[2] else (1 if allowed[1] else 0)
                lp=0.0
            elif kinds[i]==4:
                a=0 if allowed[0] else (1 if allowed[1] else 2)
                lp=0.0
            elif kinds[i]==3:
                _features(i,t,fee,ease,total_queue,oldest,epoch_blocks,epoch_start,previous_h,
                          committed,running,miners,subsidy,due,cache_features)
                a,lp=_actor(cache_features,w1[i],b1[i],w2[i],b2[i],w3[i],b3[i],
                            allowed,policy_draws[tick,i],stochastic)
            else:
                best=-1e100;a=0;lp=0.0
                for candidate in range(3):
                    if not allowed[candidate]:continue
                    c=candidate!=0;r=candidate==2
                    flow=-miners[i,2]-miners[i,3]*c
                    if r:flow+=ease*miners[i,0]*(subsidy+forecast_fraction*fee)-miners[i,1]*miners[i,0]-miners[i,4]
                    transition=0.0
                    if c and not committed[i]:transition+=miners[i,7]
                    if not c and committed[i]:transition+=miners[i,8]
                    if r and not running[i]:transition+=miners[i,5]
                    if not r and running[i]:transition+=miners[i,6]
                    # At the slow participation clock every feasible candidate
                    # is compared over the same daily business horizon. The
                    # fast operating clock uses the short amortization window.
                    horizon=dt if kinds[i]==1 else (participation_horizon if due else amort)
                    score=horizon*flow-transition
                    current=2 if running[i] else (1 if committed[i] else 0)
                    if score>best+1e-12 or (abs(score-best)<=1e-12 and candidate==current):
                        best=score;a=candidate
            if collect and i==focal:
                _features(i,t,fee,ease,total_queue,oldest,epoch_blocks,epoch_start,previous_h,
                          committed,running,miners,subsidy,due,features[tick])
                actions[tick]=a;logprobs[tick]=lp;masks[tick]=allowed
            new_c=a!=0;new_r=a==2
            last_actions[i]=a
            if tick>=int(round(warm/dt)):
                ledger[i,2]+=dt*miners[i,1]*miners[i,0]*new_r
                ledger[i,3]+=dt*miners[i,2];ledger[i,4]+=dt*miners[i,3]*new_c
                ledger[i,5]+=dt*miners[i,4]*new_r
                if new_r and not running[i]:ledger[i,6]+=miners[i,5];switches[i]+=1
                if not new_r and running[i]:ledger[i,6]+=miners[i,6];switches[i]+=1
                if new_c and not committed[i]:ledger[i,7]+=miners[i,7];entries[i]+=1
                if not new_c and committed[i]:ledger[i,8]+=miners[i,8];departures[i]+=1
                operation[i]+=dt*new_r
            committed[i]=new_c;running[i]=new_r
        active=0.0;hhi=0.0;groups=0
        for i in range(5):
            if running[i]:active+=miners[i,0];groups+=1
        if active>0:
            for i in range(5):
                if running[i]:hhi+=(miners[i,0]/active)**2
        trace[day,0]+=active*dt;trace[day,1]+=hhi*dt;trace[day,2]+=dt*(active>0)
        hash_history[tick%(lag+1)]=active
        if tick>=int(round(warm/dt)):
            stats[0]+=dt*active;stats[1]+=dt*hhi;stats[2]+=dt*(active>0);stats[3]+=dt*(active==0)
            stats[4]+=dt*groups;stats[5]+=dt*(active<.25)
            if active<.25:low_spell+=dt;low_max=max(low_max,low_spell)
            else:low_spell=0.0
        end=(tick+1)*dt
        while t<end-1e-10:
            rate=ease*active
            block_time=t+hazard/rate if rate>0 else 1e100
            stop=min(end,block_time)
            mass=rho*(stop-t)
            if queue[current_slot]<1e-12:starts[current_slot]=t
            queue[current_slot]+=mass
            income=mass*bids[current_slot];arrived_fees+=income
            if t>=warm:measured_arrived+=income
            tick_arrived+=income
            hazard=max(0.0,hazard-rate*(stop-t));t=stop
            if block_time<=end:
                collected=0.0
                if endogenous:
                    remaining=1.0
                    for _ in range(cohort_count):
                        best=-1;best_bid=-1.0
                        for slot in range(cohort_count):
                            if queue[slot]>1e-12 and bids[slot]>best_bid:best=slot;best_bid=bids[slot]
                        if best<0:break
                        taken=min(remaining,queue[best]);collected+=taken*bids[best]
                        if t>=warm:
                            served_mass+=taken
                            delay_integral+=taken*(t-starts[best]-taken/(2*rho))
                        starts[best]+=taken/rho;queue[best]-=taken;remaining-=taken
                        if remaining<1e-12:break
                    served_fees+=collected
                else:collected=external_fees[day]
                if t>=warm:measured_served+=collected
                # Deposit current fees into the next k block payments, including this block.
                for future in range(smooth):pending_payments[(pending_index+future)%smooth]+=collected/smooth
                paid=pending_payments[pending_index];pending_payments[pending_index]=0
                pending_index=(pending_index+1)%smooth;balance+=collected-paid
                u=winners[events]*active;winner=4
                for i in range(5):
                    if running[i]:
                        u-=miners[i,0]
                        if u<=0:winner=i;break
                trace[day,3]+=1;trace[day,4]+=collected
                # Block rows carry the queue-service amount and the smoothed
                # payment separately.  Arrivals/expiry are carried by the
                # decision row at the end of this tick.
                if collect_ledger:
                    event_ledger[ledger_count,0]=ledger_count
                    event_ledger[ledger_count,1]=t
                    event_ledger[ledger_count,2]=1
                    event_ledger[ledger_count,3]=day
                    event_ledger[ledger_count,4]=active
                    event_ledger[ledger_count,5]=ease
                    event_ledger[ledger_count,6]=ease
                    event_ledger[ledger_count,7]=epoch_blocks
                    event_ledger[ledger_count,8]=t-epoch_start
                    event_ledger[ledger_count,9]=queue.sum()
                    event_ledger[ledger_count,10]=(queue*bids).sum()
                    event_ledger[ledger_count,12]=collected
                    event_ledger[ledger_count,14]=paid
                    event_ledger[ledger_count,15]=subsidy
                    event_ledger[ledger_count,16]=winner
                    for j in range(5): event_ledger[ledger_count,17+j]=last_actions[j]
                    ledger_count+=1
                if t>=warm:
                    ledger[winner,0]+=subsidy;ledger[winner,1]+=paid;blocks[winner]+=1
                    gap=t-last_block;gap_sum+=gap;gap_sq+=gap*gap;gap_count+=1;gap_max=max(gap_max,gap)
                    last_block=t
                epoch_blocks+=1
                if adjust and epoch_blocks>=retarget:
                    old_ease=ease
                    observed_span=t-epoch_start
                    # ``observed_span`` is in simulator time units and
                    # ``retarget`` is the number of blocks; their ratio is
                    # the normalized epoch-span multiplier.
                    ease*=min(4.0,max(.25,observed_span/retarget))
                    epoch_blocks=0;epoch_start=t
                    if t>=warm:stats[6]+=1
                    if collect_ledger:
                        event_ledger[ledger_count,0]=ledger_count
                        event_ledger[ledger_count,1]=t
                        event_ledger[ledger_count,2]=2
                        event_ledger[ledger_count,3]=day
                        event_ledger[ledger_count,4]=active
                        event_ledger[ledger_count,5]=old_ease
                        event_ledger[ledger_count,6]=ease
                        event_ledger[ledger_count,7]=retarget
                        event_ledger[ledger_count,8]=observed_span
                        event_ledger[ledger_count,9]=queue.sum()
                        event_ledger[ledger_count,10]=(queue*bids).sum()
                        event_ledger[ledger_count,15]=subsidy
                        for j in range(5): event_ledger[ledger_count,17+j]=last_actions[j]
                        ledger_count+=1
                events+=1
                if events>=len(hazards):raise ValueError('Block random tape exhausted')
                hazard=hazards[events]
        if collect_ledger:
            # Decision rows close the fee-workload increments for the tick.
            # Queue mass is recorded separately from fee value, so a replay
            # can test both service and expiration without trusting summaries.
            event_ledger[ledger_count,0]=ledger_count
            event_ledger[ledger_count,1]=(tick+1)*dt
            event_ledger[ledger_count,2]=0
            event_ledger[ledger_count,3]=day
            event_ledger[ledger_count,4]=active
            event_ledger[ledger_count,5]=ease
            event_ledger[ledger_count,6]=ease
            event_ledger[ledger_count,7]=epoch_blocks
            event_ledger[ledger_count,8]=t-epoch_start
            event_ledger[ledger_count,9]=queue.sum()
            event_ledger[ledger_count,10]=(queue*bids).sum()
            event_ledger[ledger_count,11]=tick_arrived
            event_ledger[ledger_count,13]=tick_expired
            event_ledger[ledger_count,15]=subsidy
            for j in range(5): event_ledger[ledger_count,17+j]=last_actions[j]
            ledger_count+=1
        if collect:
            after=ledger[focal,0]+ledger[focal,1]-ledger[focal,2:].sum()
            rewards[tick]=after-before
    duration=t-warm
    stats[7]=ease;stats[8]=queue.sum();stats[9]=(queue*bids).sum()
    stats[10]=arrived_fees-served_fees-expired_fees-stats[9]
    stats[11]=served_mass;stats[12]=delay_integral;stats[13]=balance
    stats[14]=max(gap_max,t-last_block);stats[15]=gap_sum;stats[16]=gap_sq;stats[17]=gap_count
    detail=np.array([measured_arrived,measured_served,measured_expired,low_max,duration,
                     opening_queue,opening_balance])
    return (ledger,operation,entries,departures,switches,blocks,stats,detail,trace,
            features,actions,logprobs,rewards,masks,event_ledger,ledger_count)


def run(config, fee_loads, reference_mean_fee, seed, policy_kinds=None, actor=None,
        focal=0, stochastic=False, collect=False, subsidy_path=None, external_fees=None,
        python_reference=False, transition_cost_basis='unit_cost', collect_ledger=False):
    config.validate()
    days=config.warmup_days+config.evaluation_days
    fees=np.asarray(fee_loads,dtype=float)
    if len(fees)!=days or np.any(~np.isfinite(fees)) or np.any(fees<0):raise ValueError('Invalid fee load path')
    miners=miner_parameters(config,reference_mean_fee,transition_cost_basis)
    kinds=np.asarray(policy_kinds if policy_kinds is not None else [2]*5,dtype=np.int64)
    if len(kinds)!=5 or np.any((kinds<0)|(kinds>4)):raise ValueError('Five valid policy kinds required')
    ticks=days*1440//config.decision_minutes
    # Unit-hazard and winner streams have independent generator roots.
    hazards=np.random.default_rng(seed+404).exponential(size=days*144*16+5000)
    winners=np.random.default_rng(seed+505).random(len(hazards))
    draws=np.random.default_rng(seed+606).random((ticks,5))
    parameters=np.array([config.decision_minutes/10,config.warmup_days*144,
                         config.retarget_blocks,config.participation_days*144,config.rho,config.expiry_days,
                         config.allow_timing,config.allow_exit,config.adjust_difficulty,config.endogenous_fees,
                         config.threshold_hours*6,config.smoothing_blocks,
                         max(1,config.observation_lag_minutes//config.decision_minutes),
                         config.threshold_fee_fraction,config.participation_horizon_hours*6],dtype=float)
    # External reward replay is known only with one-day lag. It is a stated
    # counterfactual, not a conserving mempool or a prediction of today's fees.
    external=np.asarray(external_fees if external_fees is not None else
                        np.concatenate(([reference_mean_fee],fees[:-1])),dtype=float)
    subsidies=np.asarray(subsidy_path if subsidy_path is not None else
                         np.full(days,config.subsidy_btc*max(config.subsidy_s,config.subsidy_floor_s)),dtype=float)
    if actor is None:
        width=1;weights=[np.zeros((width,14)),np.zeros(width),np.zeros((width,width)),
                         np.zeros(width),np.zeros((3,width)),np.zeros(3)]
        weights=[np.stack([a]*5) for a in weights]
    else:
        weights=[np.ascontiguousarray(a,dtype=np.float64) for a in actor]
        if weights[0].ndim==2:weights=[np.stack([a]*5) for a in weights]
        if weights[0].shape[0]!=5:raise ValueError('Five actor weight sets required')
    if np.any(kinds==3) and actor is None:raise ValueError('PPO actor weights required')
    if collect and config.warmup_days:raise ValueError('Training trajectories require warmup_days=0')
    if len(external)!=days or len(subsidies)!=days or np.any(external<0) or np.any(subsidies<0):
        raise ValueError('Invalid external fee or subsidy path')
    kernel=_kernel.py_func if python_reference else _kernel
    result=kernel(fees,external,subsidies,miners,parameters,hazards,winners,draws,kinds,focal,
                   *weights,stochastic,collect,collect_ledger)
    (ledger,operation,entries,departures,switches,blocks,stats,detail,trace,features,
     actions,logprobs,rewards,masks,event_ledger,ledger_count)=result
    elapsed=detail[4];hours=elapsed/6
    profits=ledger[:,0]+ledger[:,1]-ledger[:,2:].sum(axis=1)
    count=int(blocks.sum());mean_gap=stats[15]/count if count else None
    cv=math.sqrt(max(0,stats[16]/count-mean_gap**2))/mean_gap if count and mean_gap else None
    summary=dict(net_profit_btc=float(profits.sum()), net_profit_btc_per_hour=float(profits.sum()/hours),
                 elapsed_hours=float(hours), blocks=count,
                 active_hashrate=float(stats[0]/elapsed),
                 active_hhi=float(stats[1]/stats[2]) if stats[2] else None,
                 production_hhi=float(np.sum((blocks/count)**2)) if count else None,
                 active_groups=float(stats[4]/elapsed), zero_hashrate_share=float(stats[3]/elapsed),
                 low_hashrate_share=float(stats[5]/elapsed), longest_low_hashrate_hours=float(detail[3]/6),
                 block_time_cv=cv, longest_no_block_hours=float(stats[14]/6),
                 retargets=int(stats[6]), final_ease=float(stats[7]), pending_workload=float(stats[8]),
                 pending_fee_btc=float(stats[9]), fee_conservation_error=float(stats[10]),
                 served_workload=float(stats[11]), mean_served_wait_hours=float(stats[12]/stats[11]/6) if stats[11] else None,
                 smoothing_balance_btc=float(stats[13]), gross_subsidy_btc=float(ledger[:,0].sum()),
                 smoothing_opening_btc=float(detail[6]),
                 gross_fee_receipts_btc=float(ledger[:,1].sum()), collected_fees_btc=float(detail[1]),
                 expired_fees_btc=float(detail[2]), fee_inflow_btc=float(detail[0]),
                 transition_count=int(switches.sum()), entry_count=int(entries.sum()), exit_count=int(departures.sum()),
                 operation_share=float(operation.sum()/(5*elapsed)))
    summary['measurement_fee_conservation_error']=float(detail[5]+detail[0]-detail[1]-detail[2]-stats[9]) if config.endogenous_fees else None
    summary['smoothing_conservation_error']=float(detail[6]+detail[1]-ledger[:,1].sum()-stats[13])
    total=summary['gross_subsidy_btc']+summary['gross_fee_receipts_btc']
    summary['eta_realized']=summary['gross_fee_receipts_btc']/total if total else None
    miner_rows=[]
    for i in range(5):
        miner_rows.append(dict(agent=i, hashrate=float(miners[i,0]), unit_cost=float(miners[i,1]),
                               profit_btc=float(profits[i]),profit_btc_per_hour=float(profits[i]/hours),
                               operation_share=float(operation[i]/elapsed), blocks=int(blocks[i]),
                               subsidy_btc=float(ledger[i,0]),fee_receipts_btc=float(ledger[i,1]),
                               cost_btc=float(ledger[i,2:].sum()),switch_cost_btc=float(ledger[i,6]),
                               entry_cost_btc=float(ledger[i,7]),exit_cost_btc=float(ledger[i,8])))
    return dict(summary=summary, miners=miner_rows, trace=trace,
                training=dict(features=features,actions=actions,logprobs=logprobs,rewards=rewards,masks=masks),
                ledger=ledger,
                event_ledger=event_ledger[:ledger_count] if collect_ledger else np.zeros((0, 22)),
                event_ledger_count=int(ledger_count),
                event_ledger_schema_version='1.0' if collect_ledger else None)
