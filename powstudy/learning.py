"""Individual-reward masked MLP PPO and validation-selected response search.

No actor or critic reads future fees, opponents' private costs, or random tapes.
Frozen evaluation retains the stochastic categorical policy used in training.
The linear reference learner is not used for the main study.
"""
from dataclasses import asdict,dataclass,replace
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import numpy as np
from numba import njit
import torch
from torch import nn
from .calibration import empirical_path
from .simulator import run


@dataclass(frozen=True)
class PPOSettings:
    width:int=32
    learning_rate:float=3e-4
    epochs:int=4
    minibatch:int=4096
    clip:float=.2
    entropy:float=.002
    gae_lambda:float=.99
    discount_half_life_hours:float=48.
    max_gradient_norm:float=.5
    target_kl:float=.03
    training_days:int=28
    response_rounds:int=6
    clone_epochs:int=12


class ActorCritic(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(14,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,3))
        self.critic=nn.Sequential(nn.Linear(14,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        for net in (self.actor,self.critic):
            for layer in net:
                if isinstance(layer,nn.Linear):
                    nn.init.orthogonal_(layer.weight,math.sqrt(2));nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight,.01)

    def distribution(self,x,mask):
        return torch.distributions.Categorical(logits=self.actor(x).masked_fill(~mask,-1e9))

    def actor_arrays(self):
        return [a.detach().cpu().numpy().astype(np.float64).copy()
                for layer in (self.actor[0],self.actor[2],self.actor[4])
                for a in (layer.weight,layer.bias)]


def stack_actors(models):
    arrays=[m.actor_arrays() for m in models]
    return [np.stack([a[j] for a in arrays]) for j in range(6)]


@njit(cache=True)
def generalized_advantages(rewards,values,gamma,lam):
    advantages=np.empty(len(rewards),np.float64);carry=0.
    for t in range(len(rewards)-1,-1,-1):
        next_value=values[t+1] if t+1<len(values) else 0.
        delta=rewards[t]+gamma*next_value-values[t]
        carry=delta+gamma*lam*carry;advantages[t]=carry
    return advantages,advantages+values


def tensors(trajectory):
    return (torch.tensor(trajectory['features'],dtype=torch.float32),
            torch.tensor(trajectory['masks'],dtype=torch.bool),
            torch.tensor(trajectory['actions'],dtype=torch.long))


def clone_threshold(model,trajectory,settings,generator):
    """Behavioral warm start uses state-action pairs, never future labels."""
    x,mask,actions=tensors(trajectory)
    optimizer=torch.optim.Adam(model.actor.parameters(),lr=1e-3)
    final=0.
    for epoch in range(settings.clone_epochs):
        order=torch.randperm(len(x),generator=generator)
        for start in range(0,len(x),settings.minibatch):
            ix=order[start:start+settings.minibatch]
            loss=-model.distribution(x[ix],mask[ix]).log_prob(actions[ix]).mean()
            optimizer.zero_grad();loss.backward();optimizer.step();final=float(loss.detach())
    with torch.no_grad():
        accuracy=float((model.distribution(x,mask).logits.argmax(-1)==actions).float().mean())
    return dict(clone_loss=final,clone_accuracy=accuracy,samples=len(x))


def update_ppo(model,optimizer,trajectory,settings,generator,reward_scale,minutes):
    x,mask,actions=tensors(trajectory)
    old_log=torch.tensor(trajectory['logprobs'],dtype=torch.float32)
    with torch.no_grad():values=model.critic(x).squeeze(-1).numpy().astype(float)
    gamma=math.exp(-math.log(2)*minutes/(settings.discount_half_life_hours*60))
    adv,returns=generalized_advantages(trajectory['rewards']/reward_scale,values,gamma,settings.gae_lambda)
    adv=torch.tensor((adv-adv.mean())/(adv.std()+1e-8),dtype=torch.float32)
    returns=torch.tensor(returns,dtype=torch.float32)
    diagnostics=[];stopped=False
    for epoch in range(settings.epochs):
        order=torch.randperm(len(x),generator=generator)
        for start in range(0,len(x),settings.minibatch):
            ix=order[start:start+settings.minibatch]
            distribution=model.distribution(x[ix],mask[ix]);logp=distribution.log_prob(actions[ix])
            logratio=logp-old_log[ix];ratio=logratio.exp()
            unclipped=ratio*adv[ix]
            clipped=ratio.clamp(1-settings.clip,1+settings.clip)*adv[ix]
            policy_loss=-torch.minimum(unclipped,clipped).mean()
            entropy=distribution.entropy().mean()
            value_loss=.5*(model.critic(x[ix]).squeeze(-1)-returns[ix]).pow(2).mean()
            loss=policy_loss+.5*value_loss-settings.entropy*entropy
            optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),settings.max_gradient_norm);optimizer.step()
            with torch.no_grad():
                kl=float(((ratio-1)-logratio).mean())
            diagnostics.append(dict(loss=float(loss.detach()),policy_loss=float(policy_loss.detach()),
                                    value_loss=float(value_loss.detach()),entropy=float(entropy.detach()),kl=kl))
            if kl>settings.target_kl:stopped=True;break
        if stopped:break
    return dict(samples=len(x),minibatches=len(diagnostics),kl_early_stop=stopped,
                gamma=gamma,normalized_reward_scale=reward_scale,
                **{k:float(np.mean([r[k] for r in diagnostics])) for k in diagnostics[0]})


def save_profile(models,path,metadata):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    torch.save([m.state_dict() for m in models],path/'profile.pt')
    weights=stack_actors(models)
    np.savez_compressed(path/'actors.npz',**{f'w{j}':a for j,a in enumerate(weights)})
    metadata=dict(metadata,weights_sha256=sha256((path/'actors.npz').read_bytes()).hexdigest())
    (path/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


def load_actors(path):
    path=Path(path)
    metadata=json.loads((path/'metadata.json').read_text())
    if sha256((path/'actors.npz').read_bytes()).hexdigest()!=metadata['weights_sha256']:
        raise ValueError('Policy snapshot hash mismatch')
    with np.load(path/'actors.npz') as snapshot:
        return [snapshot[f'w{j}'].copy() for j in range(6)]


def train_profile(config,calibration_loads,reference_mean,root_seed,output,settings=None):
    """Rotating PPO responses to uniformly sampled frozen snapshot profiles.

    The stored population contains prior whole-profile snapshots; opponents
    are frozen within a rollout. This is not a meta-game equilibrium solver.
    Every independently trained root bundle has its own population and RNGs.
    """
    settings=settings or PPOSettings()
    torch.set_num_threads(1);torch.manual_seed(root_seed)
    generator=torch.Generator().manual_seed(root_seed+77)
    rng=np.random.default_rng(root_seed+88)
    models=[ActorCritic(settings.width) for _ in range(5)]
    optimizers=[torch.optim.Adam(m.parameters(),lr=settings.learning_rate) for m in models]
    training=replace(config,warmup_days=0,evaluation_days=settings.training_days)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    logs=[]
    for i in range(5):
        fees=empirical_path(calibration_loads,settings.training_days,root_seed+100+i)
        trajectory=run(training,fees,reference_mean,root_seed+200+i,[2]*5,focal=i,collect=True)['training']
        logs.append(dict(stage='clone',agent=i,**clone_threshold(models[i],trajectory,settings,generator)))
    population=[stack_actors(models)]
    started=time.time()
    for round_ in range(settings.response_rounds):
        round_logs=[]
        for i in range(5):
            opponent=int(rng.integers(len(population)))
            weights=[a.copy() for a in population[opponent]]
            for j,array in enumerate(models[i].actor_arrays()):weights[j][i]=array
            fees=empirical_path(calibration_loads,settings.training_days,root_seed+1000+round_*50+i)
            result=run(training,fees,reference_mean,root_seed+2000+round_*50+i,[3]*5,
                       actor=weights,focal=i,collect=True,stochastic=True)
            scale=(config.subsidy_btc+reference_mean)*result['miners'][i]['hashrate']
            diagnostics=update_ppo(models[i],optimizers[i],result['training'],settings,generator,
                                   scale,config.decision_minutes)
            record=dict(stage='ppo',round=round_,agent=i,opponent_snapshot=opponent,
                        profit_btc_per_hour=result['miners'][i]['profit_btc_per_hour'],**diagnostics)
            logs.append(record);round_logs.append(record)
        population.append(stack_actors(models))
        save_profile(models,output/f'round_{round_:02d}',dict(root_seed=root_seed,round=round_,config=asdict(config),
                                                           settings=asdict(settings),seconds=time.time()-started))
        print(json.dumps(dict(training_seed=root_seed,round=round_,seconds=round(time.time()-started,1),
                              average_training_profit=float(np.mean([r['profit_btc_per_hour'] for r in round_logs])))),flush=True)
    save_profile(models,output/'final',dict(root_seed=root_seed,config=asdict(config),settings=asdict(settings),
                                          seconds=time.time()-started,population_size=len(population)))
    (output/'training.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in logs))
    return dict(root_seed=root_seed,seconds=time.time()-started,population_size=len(population),
                samples=sum(r.get('samples',0) for r in logs),config=asdict(config),settings=asdict(settings))


def train_deviation(config,calibration_loads,reference_mean,profile_path,focal,seed,
                    output,updates=6,settings=None):
    """Independent unilateral search, not retraining opponents."""
    settings=settings or PPOSettings()
    torch.set_num_threads(1);torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed+77)
    model=ActorCritic(settings.width)
    states=torch.load(Path(profile_path)/'profile.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(states[focal])
    weights=load_actors(profile_path)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings.learning_rate)
    training=replace(config,warmup_days=0,evaluation_days=settings.training_days)
    logs=[]
    for update in range(updates):
        for j,a in enumerate(model.actor_arrays()):weights[j][focal]=a
        fees=empirical_path(calibration_loads,settings.training_days,seed+1000+update)
        r=run(training,fees,reference_mean,seed+2000+update,[3]*5,actor=weights,focal=focal,collect=True,stochastic=True)
        scale=(config.subsidy_btc+reference_mean)*r['miners'][focal]['hashrate']
        logs.append(update_ppo(model,optimizer,r['training'],settings,gen,scale,config.decision_minutes))
    models=[]
    for i,state in enumerate(states):
        m=ActorCritic(settings.width);m.load_state_dict(state);models.append(m)
    models[focal]=model
    save_profile(models,output,dict(kind='unilateral_response',focal=focal,seed=seed,updates=updates,
                                   config=asdict(config),settings=asdict(settings)))
    (Path(output)/'training.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in logs))
