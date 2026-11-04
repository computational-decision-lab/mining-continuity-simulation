"""Small stochastic-game environment with exact event times within decision ticks.

Units are normalized: one time unit is ten calendar minutes, sum(hashrate)=1.
All default parameters are illustrative; none are empirical calibrations.
"""

from dataclasses import dataclass
from heapq import heappop, heappush, nsmallest
from math import exp, inf, isclose, isfinite
from random import Random
from statistics import mean, pstdev


@dataclass(frozen=True)
class Miner:
    hashrate: float
    unit_cost: float
    common_fixed: float
    ready_fixed: float
    running_fixed: float
    switch_on: float
    switch_off: float
    enter: float
    exit: float


def make_miners(mean_cost=0.85, spread=2.0, permutation_seed=None):
    """Exactly preserve the hashrate-weighted mean, including after permutation."""
    if not isfinite(mean_cost) or mean_cost < 0 or not isfinite(spread) or spread < 1:
        raise ValueError("Nonnegative mean and spread >= 1 required")
    hashrates = (0.30, 0.25, 0.20, 0.15, 0.10)
    ranks = [spread ** (j/4) for j in range(5)]
    if permutation_seed is not None:
        Random(permutation_seed).shuffle(ranks)
    scale = mean_cost / sum(h*v for h, v in zip(hashrates, ranks))
    return tuple(
        Miner(h, v*scale, 0.015*h, 0.004*h, 0.01*h,
              0.08*h, 0.02*h, 0.20*h, 0.05*h)
        for h, v in zip(hashrates, ranks)
    )


@dataclass(frozen=True)
class WorldConfig:
    dt: float = 0.25
    horizon: float = 160.0
    base_subsidy: float = 0.9
    subsidy_s: float = 0.5
    initial_ease: float = 1.0
    target_block_time: float = 1.0
    base_block_rate: float = 1.0
    retarget_blocks: int = 20
    participation_interval: float = 10.0
    block_capacity: int = 10
    fee_min: float = 0.01
    fee_max: float = 0.08
    arrival_rates: tuple[float, float] = (1.0, 6.0)
    demand_switch_rate: float = 0.04
    external_fees: tuple[float, float] = (0.05, 0.30)
    feedback: bool = True
    endogenous_fees: bool = True
    retarget: bool = True
    allow_exit: bool = True
    allow_timing: bool = True
    low_hashrate_threshold: float = 0.25

    def __post_init__(self):
        positive = (self.dt, self.horizon, self.initial_ease,
                    self.target_block_time, self.base_block_rate,
                    self.participation_interval)
        nonnegative = (self.base_subsidy, self.subsidy_s, self.fee_min,
                       self.fee_max, *self.arrival_rates, *self.external_fees,
                       self.demand_switch_rate)
        if any(not isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Positive finite time/rate scales required")
        if any(not isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError("Rewards and demand parameters must be finite/nonnegative")
        if self.fee_max < self.fee_min or len(self.arrival_rates) != 2 or len(self.external_fees) != 2:
            raise ValueError("Invalid bounded fees or two-state demand")
        for duration in (self.horizon, self.participation_interval):
            if not isclose(duration/self.dt, round(duration/self.dt), abs_tol=1e-10):
                raise ValueError("Horizon and participation interval must be multiples of dt")
        if not isinstance(self.retarget_blocks, int) or self.retarget_blocks < 1:
            raise ValueError("Positive integer retarget interval required")
        if not isinstance(self.block_capacity, int) or self.block_capacity < 1:
            raise ValueError("Positive integer block capacity required")
        if not 0 <= self.low_hashrate_threshold <= 1:
            raise ValueError("Low-hashrate threshold must be in [0,1]")

    @property
    def ticks(self):
        return round(self.horizon/self.dt)

    @property
    def queue_feedback(self):
        return self.feedback and self.endogenous_fees

    @property
    def difficulty_feedback(self):
        return self.feedback and self.retarget


@dataclass(frozen=True)
class DemandTape:
    # State is latent to policies. Tx arrivals are pre-generated but only revealed on arrival.
    states: tuple[int, ...]
    transactions: tuple[tuple[float, float, int], ...]  # calendar time, fee, id
    external_fee_path: tuple[float, ...] | None = None


def generate_tape(config: WorldConfig, seed: int) -> DemandTape:
    states_rng, arrival_rng, fee_rng = (Random(seed+salt) for salt in (101, 202, 303))
    state, states, transactions, tx_id = 0, [], [], 0
    flip_probability = 1-exp(-config.demand_switch_rate*config.dt)
    for tick in range(config.ticks):
        if tick and states_rng.random() < flip_probability:
            state = 1-state
        states.append(state)
        start, end = tick*config.dt, (tick+1)*config.dt
        rate = config.arrival_rates[state]
        t = start + arrival_rng.expovariate(rate) if rate else inf
        while t < end:
            transactions.append((t, fee_rng.uniform(config.fee_min, config.fee_max), tx_id))
            tx_id += 1
            t += arrival_rng.expovariate(rate)
    return DemandTape(tuple(states), tuple(transactions))


def retarget_ease(ease: float, elapsed: float, blocks: int, target: float) -> float:
    """An ease multiplier rises when blocks take longer than their target."""
    if min(ease, elapsed, target) <= 0 or blocks < 1:
        raise ValueError("Positive ease, elapsed time, blocks and target required")
    return ease * min(4.0, max(0.25, elapsed/(blocks*target)))


@dataclass(frozen=True)
class Observation:
    subsidy: float
    available_fee: float
    queue_size: int | None
    ease: float
    previous_hashrate: float
    committed: bool
    running: bool
    participation_due: bool
    allowed_actions: tuple[int, ...]
    # actions: 0=leave/stay out, 1=ready but wait, 2=ready and run


class Environment:
    def __init__(self, config: WorldConfig, miners: tuple[Miner, ...], seed: int,
                 tape: DemandTape | None = None, subsidy_path=None, record_trace=False):
        if not miners or any(
            not isfinite(m.hashrate) or m.hashrate <= 0 or any(
                not isfinite(value) or value < 0
                for value in (m.unit_cost, m.common_fixed, m.ready_fixed,
                              m.running_fixed, m.switch_on, m.switch_off, m.enter, m.exit)
            ) for m in miners
        ):
            raise ValueError("Miners must have positive hashrates and nonnegative costs")
        if not isclose(sum(m.hashrate for m in miners), 1.0, abs_tol=1e-10):
            raise ValueError("Potential hashrate must sum to one")
        self.config, self.miners = config, miners
        self.tape = tape or generate_tape(config, seed)
        if len(self.tape.states) != config.ticks:
            raise ValueError("Demand tape must cover the calendar horizon")
        if self.tape.external_fee_path is not None and (
            len(self.tape.external_fee_path) != config.ticks
            or any(not isfinite(f) or f < 0 for f in self.tape.external_fee_path)
        ):
            raise ValueError("External fee tape must be finite/nonnegative and match the horizon")
        self.subsidy_path = tuple(subsidy_path) if subsidy_path is not None else (
            (config.subsidy_s,)*config.ticks
        )
        if len(self.subsidy_path) != config.ticks or any(
            not isfinite(s) or s < 0 for s in self.subsidy_path
        ):
            raise ValueError("One finite nonnegative subsidy level per decision tick required")
        self.block_rng, self.winner_rng = Random(seed+404), Random(seed+505)
        self.hazard_left = self.block_rng.expovariate(1.0)
        self.tick, self.time, self.ease = 0, 0.0, config.initial_ease
        self.committed, self.running = [True]*len(miners), [True]*len(miners)
        self.previous_hashrate = 1.0
        self.queue, self.tx_cursor = [], 0
        self.arrived_fees = self.included_fees = 0.0
        self.included_count = 0
        self.epoch_start = 0.0
        self.epoch_blocks = 0
        self.retargets = 0
        self.blocks, self.block_times, self.rewards, self.delays = [0]*len(miners), [], [], []
        self.components = [dict(gross_subsidy=0.0, gross_fees=0.0, variable_cost=0.0,
                                common_fixed_cost=0.0, ready_fixed_cost=0.0,
                                running_fixed_cost=0.0, switching_cost=0.0,
                                entry_cost=0.0, exit_cost=0.0) for _ in miners]
        self.operating_time, self.entries, self.exits = [0.0]*len(miners), [0]*len(miners), [0]*len(miners)
        self.switches_on, self.switches_off = [0]*len(miners), [0]*len(miners)
        self.active_groups_integral = 0.0
        self.active_integral = self.hhi_integral = self.nonzero_time = 0.0
        self.zero_time = self.low_time = self.low_spell = self.longest_low_spell = 0.0
        self.record_trace, self.trace = record_trace, []

    def allowed_actions(self, i):
        due = self.tick % round(self.config.participation_interval/self.config.dt) == 0
        options = []
        for action in (0, 1, 2):
            new_committed = action != 0
            if new_committed != self.committed[i] and (not due or not self.config.allow_exit):
                continue
            if action == 1 and not self.config.allow_timing:
                continue
            options.append(action)
        return tuple(options)

    def observe(self, i):
        if self.tick >= self.config.ticks:
            raise RuntimeError("Episode is complete")
        if self.config.queue_feedback:
            available_fee = -sum(tx[0] for tx in nsmallest(self.config.block_capacity, self.queue))
            queue_size = len(self.queue)
        else:
            available_fee = self.external_fee()
            queue_size = None
        return Observation(
            self.config.base_subsidy*self.subsidy_path[self.tick], available_fee,
            queue_size, self.ease, self.previous_hashrate, self.committed[i],
            self.running[i], self.tick % round(self.config.participation_interval/self.config.dt) == 0,
            self.allowed_actions(i),
        )

    def external_fee(self):
        return (self.tape.external_fee_path[self.tick] if self.tape.external_fee_path is not None
                else self.config.external_fees[self.tape.states[self.tick]])

    def profit(self, i):
        c = self.components[i]
        return c['gross_subsidy']+c['gross_fees']-sum(v for k, v in c.items() if k.endswith('cost'))

    def step(self, actions):
        if self.tick >= self.config.ticks:
            raise RuntimeError("Episode is complete")
        if len(actions) != len(self.miners) or any(
            a not in self.allowed_actions(i) for i, a in enumerate(actions)
        ):
            raise ValueError("Actions must obey simultaneous participation and timing masks")
        initial_profit = [self.profit(i) for i in range(len(self.miners))]
        cfg, dt = self.config, self.config.dt
        subsidy = cfg.base_subsidy*self.subsidy_path[self.tick]
        external_fee = self.external_fee()
        for i, (miner, action) in enumerate(zip(self.miners, actions)):
            committed, running = action != 0, action == 2
            c = self.components[i]
            if committed and not self.committed[i]:
                c['entry_cost'] += miner.enter
                self.entries[i] += 1
            elif not committed and self.committed[i]:
                c['exit_cost'] += miner.exit
                self.exits[i] += 1
            if running and not self.running[i]:
                c['switching_cost'] += miner.switch_on
                self.switches_on[i] += 1
            elif not running and self.running[i]:
                c['switching_cost'] += miner.switch_off
                self.switches_off[i] += 1
            c['common_fixed_cost'] += dt*miner.common_fixed
            c['ready_fixed_cost'] += dt*miner.ready_fixed*committed
            c['running_fixed_cost'] += dt*miner.running_fixed*running
            c['variable_cost'] += dt*miner.unit_cost*miner.hashrate*running
            self.operating_time[i] += dt*running
            self.committed[i], self.running[i] = committed, running
        active = sum(m.hashrate*a for m, a in zip(self.miners, self.running))
        self.active_integral += active*dt
        self.active_groups_integral += sum(self.running)*dt
        if active:
            self.hhi_integral += dt*sum((m.hashrate/active)**2 for m, a in zip(self.miners, self.running) if a)
            self.nonzero_time += dt
        else:
            self.zero_time += dt
        if active < cfg.low_hashrate_threshold:
            self.low_time += dt
            self.low_spell += dt
            self.longest_low_spell = max(self.longest_low_spell, self.low_spell)
        else:
            self.low_spell = 0.0

        end = (self.tick+1)*dt
        while self.time < end:
            intensity = cfg.base_block_rate*self.ease*active
            next_block = self.time+self.hazard_left/intensity if intensity else inf
            next_tx = self.tape.transactions[self.tx_cursor][0] if (
                cfg.queue_feedback and self.tx_cursor < len(self.tape.transactions)
            ) else inf
            t = min(end, next_block, next_tx)
            self.hazard_left = max(0.0, self.hazard_left-intensity*(t-self.time))
            self.time = t
            if t == next_tx:
                arrival, fee, tx_id = self.tape.transactions[self.tx_cursor]
                heappush(self.queue, (-fee, tx_id, arrival))
                self.arrived_fees += fee
                self.tx_cursor += 1
            elif t == next_block:
                fee = external_fee
                if cfg.queue_feedback:
                    fee = 0.0
                    for _ in range(min(cfg.block_capacity, len(self.queue))):
                        negative_fee, _, arrival = heappop(self.queue)
                        fee -= negative_fee
                        self.delays.append(t-arrival)
                        self.included_count += 1
                    self.included_fees += fee
                draw, winner = self.winner_rng.random()*active, None
                for i, (miner, running) in enumerate(zip(self.miners, self.running)):
                    if running:
                        draw -= miner.hashrate
                        if draw <= 0:
                            winner = i
                            break
                if winner is None:
                    raise RuntimeError("Positive intensity without an active winner")
                self.components[winner]['gross_subsidy'] += subsidy
                self.components[winner]['gross_fees'] += fee
                self.blocks[winner] += 1
                self.block_times.append(t)
                self.rewards.append(subsidy+fee)
                self.epoch_blocks += 1
                if cfg.difficulty_feedback and self.epoch_blocks == cfg.retarget_blocks:
                    self.ease = retarget_ease(self.ease, t-self.epoch_start,
                                             cfg.retarget_blocks, cfg.target_block_time)
                    self.epoch_start, self.epoch_blocks = t, 0
                    self.retargets += 1
                self.hazard_left = self.block_rng.expovariate(1.0)
        self.previous_hashrate = active
        if self.record_trace:
            self.trace.append(dict(time=end, subsidy_s=self.subsidy_path[self.tick],
                                   active_hashrate=active, ease=self.ease,
                                   difficulty_relative=1/self.ease,
                                   active_groups=sum(self.running),
                                   committed_groups=sum(self.committed),
                                   queue_size=len(self.queue) if cfg.queue_feedback else None,
                                   production_blocks=sum(self.blocks),
                                   net_profit=sum(self.profit(i) for i in range(len(self.miners)))))
        self.tick += 1
        return tuple(self.profit(i)-before for i, before in enumerate(initial_profit))

    def summary(self):
        if self.tick != self.config.ticks:
            raise RuntimeError("Compare complete equal-calendar-time episodes only")
        intervals = [b-a for a, b in zip((0.0, *self.block_times[:-1]), self.block_times)]
        blocks, elapsed = sum(self.blocks), self.config.horizon
        mean_bt = mean(intervals) if intervals else None
        gross_fees = sum(c['gross_fees'] for c in self.components)
        gross_subsidy = sum(c['gross_subsidy'] for c in self.components)
        delays = sorted(self.delays)
        sorted_intervals = sorted(intervals)
        final_no_block_time = elapsed-(self.block_times[-1] if self.block_times else 0.0)
        queued_fees = -sum(tx[0] for tx in self.queue)
        if self.config.queue_feedback and not isclose(
            self.arrived_fees, self.included_fees+queued_fees, abs_tol=1e-8, rel_tol=1e-10
        ):
            raise RuntimeError("Transaction-fee conservation failed")
        result = dict(
            elapsed_time=elapsed, net_profit=sum(self.profit(i) for i in range(len(self.miners))),
            blocks=blocks, mean_block_time=mean_bt,
            block_interval_p95=sorted_intervals[max(0, int(0.95*len(sorted_intervals))-1)] if sorted_intervals else None,
            final_no_block_time=final_no_block_time,
            longest_no_block_time=max((*intervals, final_no_block_time)),
            block_time_cv=pstdev(intervals)/mean_bt if intervals and mean_bt else None,
            reward_mean=mean(self.rewards) if self.rewards else None,
            reward_sd=pstdev(self.rewards) if self.rewards else None,
            fee_mean=gross_fees/blocks if blocks else None,
            eta_realized=gross_fees/(gross_fees+gross_subsidy) if gross_fees+gross_subsidy else None,
            active_hashrate_time_weighted=self.active_integral/elapsed,
            active_groups_time_weighted=self.active_groups_integral/elapsed,
            production_hhi=sum((n/blocks)**2 for n in self.blocks) if blocks else None,
            active_hashrate_hhi=self.hhi_integral/self.nonzero_time if self.nonzero_time else None,
            zero_hashrate_duration=self.zero_time, low_hashrate_duration=self.low_time,
            longest_low_hashrate_spell=self.longest_low_spell,
            operating_share=sum(self.operating_time)/(elapsed*len(self.miners)),
            entry_count=sum(self.entries), exit_count=sum(self.exits), retarget_count=self.retargets,
            switch_on_count=sum(self.switches_on), switch_off_count=sum(self.switches_off),
            final_ease=self.ease, final_queue_size=len(self.queue) if self.config.queue_feedback else None,
            confirmation_delay_p95=delays[max(0, int(0.95*len(delays))-1)] if delays else None,
            arrived_transactions=self.tx_cursor if self.config.queue_feedback else None,
            included_transactions=self.included_count if self.config.queue_feedback else None,
            fee_conservation_error=self.arrived_fees-self.included_fees-queued_fees if self.config.queue_feedback else None,
        )
        result['net_profit_per_hour'] = result['net_profit']/(elapsed/6.0)
        for name in self.components[0]:
            result[name] = sum(c[name] for c in self.components)
        return result
