import unittest
from dataclasses import replace
import math
import numpy as np
import torch
from powstudy.learning import ActorCritic,PPOSettings,generalized_advantages,update_ppo,stack_actors
from powstudy.simulator import StudyConfig,run,_actor


class StudyLearningTests(unittest.TestCase):
    def test_numba_actor_logprob_matches_torch(self):
        torch.manual_seed(442);m=ActorCritic(8)
        rng=np.random.default_rng(22)
        for _ in range(20):
            x=rng.normal(size=14);mask=np.array([True,False,True])
            arrays=m.actor_arrays()
            action,lp=_actor(x,*arrays,mask,.42,True)
            d=m.distribution(torch.tensor(x[None,:],dtype=torch.float32),torch.tensor(mask[None,:]))
            expected=float(d.log_prob(torch.tensor([action])))
            self.assertAlmostEqual(lp,expected,5)

    def test_gae_has_independent_terminal_and_discount(self):
        a,ret=generalized_advantages(np.array([1.,2.]),np.array([.3,.5]),.9,.8)
        self.assertAlmostEqual(a[1],1.5)
        self.assertAlmostEqual(a[0],1+.9*.5-.3+.9*.8*1.5)
        np.testing.assert_allclose(ret,a+np.array([.3,.5]))

    def test_ppo_update_changes_parameters_and_preserves_masks(self):
        torch.set_num_threads(1);torch.manual_seed(58)
        model=ActorCritic(8)
        c=StudyConfig(decision_minutes=5,observation_lag_minutes=5,warmup_days=0,evaluation_days=2)
        r=run(c,np.array([.4,.8]),.6,76,[3]*5,actor=stack_actors([model]*5),collect=True,stochastic=True)
        t=r['training'];before=model.actor[0].weight.detach().clone()
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        diagnostics=update_ppo(model,opt,t,PPOSettings(width=8,epochs=2,minibatch=128),
                               torch.Generator().manual_seed(94),1.,5)
        self.assertGreater(diagnostics['samples'],0)
        self.assertFalse(torch.equal(before,model.actor[0].weight))
        self.assertTrue(all(math.isfinite(diagnostics[k]) for k in ('loss','policy_loss','value_loss','entropy','kl')))
        self.assertTrue(np.all(t['masks'][np.arange(len(t['actions'])),t['actions']]))


if __name__=='__main__':unittest.main()
