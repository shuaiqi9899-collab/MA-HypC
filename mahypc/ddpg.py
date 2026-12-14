"""Independent DDPG: attention actor, one Q, and soft target updates."""
import copy
import math
import torch
from torch.nn import functional as F
from .networks import Actor, AttentionEncoder

class Critic(AttentionEncoder):
    """Single action-value head over the shared attention encoder."""

    def __init__(self, global_state_dim, local_state_dim, action_dim, device):
        super().__init__(global_state_dim, local_state_dim, device)
        self.register_head(64 + action_dim, 1)

    def forward(self, global_states, local_states, actions):
        context = self.encode(global_states, local_states)
        return self.head(torch.cat((context, actions), dim=1))

    def Q1(self, global_states, local_states, actions):
        return self.forward(global_states, local_states, actions)

def bellman_target(reward, not_done, target_q, discount):
    return reward + not_done * discount * target_q

class DDPG:

    def __init__(self, action_dim, global_state_dim=7, local_state_dim=4, discount=0.1, tau=0.005, learning_rate=0.0003, expl_noise=2.0):
        self.config = dict(action_dim=action_dim, global_state_dim=global_state_dim, local_state_dim=local_state_dim, discount=discount, tau=tau, learning_rate=learning_rate, expl_noise=expl_noise)
        self.actor = Actor(global_state_dim, local_state_dim, action_dim, 1.0, 'cpu')
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = Critic(global_state_dim, local_state_dim, action_dim, 'cpu')
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        self.expl_noise = expl_noise
        self.total_iteration = self.actor_iterations = 0
        self.last_losses = {}

    def select_action(self, state):
        with torch.no_grad():
            g = torch.tensor(state[0], dtype=torch.float32).unsqueeze(0)
            result = self.actor(g, [state[1]])
            if not torch.isfinite(result).all():
                raise ArithmeticError('Nonfinite DDPG actor')
            return result.cpu().numpy().flatten()

    def learn(self, replay, batch_size=16):
        g, l, action, ng, nl, reward, not_done = replay.sample(batch_size)
        with torch.no_grad():
            next_action = self.actor_target(ng, nl)
            target = bellman_target(reward, not_done, self.critic_target(ng, nl, next_action), self.config['discount'])
        q = self.critic(g, l, action)
        critic_loss = F.mse_loss(q, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.check_gradients(self.critic)
        self.critic_optimizer.step()
        self.total_iteration += 1
        self.critic.requires_grad_(False)
        try:
            actor_loss = -self.critic(g, l, self.actor(g, l)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.check_gradients(self.actor)
            self.actor_optimizer.step()
            self.actor_iterations += 1
        finally:
            self.critic.requires_grad_(True)
        with torch.no_grad():
            for module, target_module in [(self.actor, self.actor_target), (self.critic, self.critic_target)]:
                for value, target_value in zip(module.parameters(), target_module.parameters()):
                    target_value.lerp_(value, self.config['tau'])
        self.last_losses = dict(critic_loss=float(critic_loss.detach()), actor_loss=float(actor_loss.detach()), target_Q_mean=float(target.mean()), action_min=float(action.min()), action_max=float(action.max()))
        if not all((math.isfinite(v) for v in self.last_losses.values())):
            raise ArithmeticError('Nonfinite DDPG update')
        return self.last_losses

    @staticmethod
    def check_gradients(module):
        if any((p.grad is not None and (not torch.isfinite(p.grad).all()) for p in module.parameters())):
            raise ArithmeticError('Nonfinite DDPG gradient')
