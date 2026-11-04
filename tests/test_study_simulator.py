import unittest
from dataclasses import replace
import numpy as np
from powstudy.simulator import StudyConfig, miner_parameters, run, _actor


class StudySimulatorTests(unittest.TestCase):
    def test_weighted_cost_mean_and_range(self):
        for order in ('ascending','descending','random','equal_size'):
            for spread in (1,1.5,3):
                c=StudyConfig(cost_order=order,cost_spread=spread)
                m=miner_parameters(c,.6)
                self.assertAlmostEqual(np.dot(m[:,0],m[:,1]),.8*(3.125+.6),12)
                self.assertAlmostEqual(m[:,1].max()/m[:,1].min(),spread,12)

    def test_mean_based_transition_costs_do_not_change_with_variable_cost_spread(self):
        homogeneous=miner_parameters(StudyConfig(cost_spread=1),.6,'mean_cost')
        dispersed=miner_parameters(StudyConfig(cost_spread=3),.6,'mean_cost')
        for column in (5,6,7,8):
            np.testing.assert_allclose(homogeneous[:,column],dispersed[:,column],rtol=0,atol=1e-12)
        self.assertFalse(np.allclose(homogeneous[:,1],dispersed[:,1]))

    def test_fee_and_cashflow_conservation_with_warmup(self):
        c=StudyConfig(warmup_days=1,evaluation_days=4,smoothing_blocks=8)
        r=run(c,np.array([.2,.5,.7,.3,.9]),.6,178)
        for key in ('fee_conservation_error','measurement_fee_conservation_error','smoothing_conservation_error'):
            self.assertLess(abs(r['summary'][key]),1e-7,key)
        for i,row in enumerate(r['miners']):
            self.assertAlmostEqual(row['profit_btc'],r['ledger'][i,:2].sum()-r['ledger'][i,2:].sum(),9)
            expected_variable = (row['unit_cost'] * row['hashrate'] *
                                 row['operation_share'] * r['summary']['elapsed_hours'] * 6)
            self.assertAlmostEqual(r['ledger'][i,2], expected_variable, 9)
        self.assertEqual(r['summary']['elapsed_hours'],96)

    def test_zero_hashrate_time_and_ownership_costs(self):
        c=StudyConfig(warmup_days=0,evaluation_days=4)
        r=run(c,np.full(4,.3),.6,98,[4]*5)
        self.assertEqual(r['summary']['blocks'],0)
        self.assertTrue(np.allclose(r['ledger'][:,2],0.0))
        self.assertIsNone(r['summary']['active_hhi'])
        self.assertAlmostEqual(r['summary']['zero_hashrate_share'],1,10)
        self.assertLess(r['summary']['net_profit_btc'],0)
        self.assertGreater(r['summary']['expired_fees_btc'],0)

    def test_zero_subsidy_can_restart_at_daily_clock(self):
        c=StudyConfig(warmup_days=0,evaluation_days=3,cost_ratio=.2,reentry_hours=0,
                      switch_minutes=0,adjust_difficulty=False,subsidy_s=0)
        r=run(c,np.array([0.,4.,4.]),.6,29)
        self.assertGreater(r['summary']['entry_count'],0)
        self.assertGreater(r['summary']['blocks'],0)
        self.assertGreater(r['summary']['active_hashrate'],0)

    def test_participation_horizon_is_a_single_transition_comparison(self):
        # With no fees/subsidy, operating is strictly dominated. A 24-hour
        # local rule waits, whereas a 72-hour rule withdraws even though no
        # operator could recover its full exit-and-reentry cost in 72 hours.
        # Both action histories and charged cash flows constrain this result.
        base=StudyConfig(warmup_days=0,evaluation_days=1,subsidy_s=0,
                         adjust_difficulty=False)
        miners=miner_parameters(base,.6)
        single=miners[:,8]/(6*miners[:,3])
        full=(miners[:,7]+miners[:,8])/(6*miners[:,3])
        self.assertTrue(np.all((single>24)&(single<72)))
        self.assertTrue(np.all(full>72))
        for hours,expected in ((24.,1),(72.,0)):
            config=replace(base,participation_horizon_hours=hours)
            for focal in range(5):
                result=run(config,np.zeros(1),.6,179,collect=True,focal=focal)
                self.assertEqual(result['training']['actions'][0],expected)
                self.assertEqual(result['summary']['exit_count'],5 if hours==72 else 0)
                self.assertEqual(result['summary']['entry_count'],0)
                self.assertEqual(result['ledger'][focal,7],0.)
                self.assertAlmostEqual(result['ledger'][focal,8],
                                       miners[focal,8] if hours==72 else 0.,10)
                self.assertAlmostEqual(result['ledger'][focal,4],
                                       0. if hours==72 else 144*miners[focal,3],10)

    def test_fixed_hashrate_poisson_process(self):
        c=StudyConfig(warmup_days=0,evaluation_days=30,allow_exit=False,
                      allow_timing=False,adjust_difficulty=False)
        r=run(c,np.full(30,.4),.6,303,[0]*5)
        self.assertAlmostEqual(r['summary']['active_hashrate'],1,8)
        self.assertAlmostEqual(r['summary']['active_hhi'],.225,8)
        self.assertLess(abs(r['summary']['blocks']-30*144),6*np.sqrt(30*144))
        self.assertEqual(r['summary']['retargets'],0)

    def test_multiple_blocks_and_retarget_inside_tick(self):
        c=StudyConfig(decision_minutes=60,observation_lag_minutes=60,
                      warmup_days=0,evaluation_days=2,retarget_blocks=36,
                      allow_exit=False,allow_timing=False)
        r=run(c,np.full(2,.5),.6,408,[0]*5)
        self.assertGreater(r['summary']['blocks'],48)
        self.assertGreater(r['summary']['retargets'],0)
        self.assertGreater(r['summary']['final_ease'],0)

    def test_compiled_matches_readable_reference(self):
        c=StudyConfig(decision_minutes=5,observation_lag_minutes=5,warmup_days=0,
                      evaluation_days=2,retarget_blocks=48,cost_ratio=.5,smoothing_blocks=3)
        a=run(c,np.array([.4,.8]),.6,409)
        b=run(c,np.array([.4,.8]),.6,409,python_reference=True)
        np.testing.assert_allclose(a['ledger'],b['ledger'],rtol=1e-11,atol=1e-9)
        np.testing.assert_allclose(a['trace'],b['trace'],rtol=1e-11,atol=1e-9)

    def test_masks_disable_timing_and_exit_for_ppo(self):
        c=StudyConfig(warmup_days=0,evaluation_days=1,allow_timing=False,allow_exit=False)
        weights=[np.zeros((2,14)),np.zeros(2),np.zeros((2,2)),np.zeros(2),np.zeros((3,2)),np.zeros(3)]
        r=run(c,np.ones(1),.6,412,[3]*5,actor=weights,collect=True,stochastic=True)
        self.assertTrue(np.all(r['training']['actions']==2))
        self.assertTrue(np.all(r['training']['masks'][:,2]))
        self.assertTrue(np.all(np.isfinite(r['training']['logprobs'])))

    def test_future_fee_input_not_in_initial_actor_features(self):
        c=StudyConfig(warmup_days=0,evaluation_days=2)
        a=run(c,np.array([.4,9.]),.6,87,collect=True)
        b=run(c,np.array([.4,.1]),.6,87,collect=True)
        np.testing.assert_array_equal(a['training']['features'][:1440],b['training']['features'][:1440])


if __name__=='__main__':unittest.main()
