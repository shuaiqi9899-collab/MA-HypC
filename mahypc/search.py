"""Multi-scale regional DDPG parameter search and episode reset handling."""
import itertools
import numpy as np
from .ddpg import DDPG
from .networks import ReplayBuffer

def run_rl(eval_fn, bounds, budget, seed, config):
    """Support-only DDPG. Episode resets never consume a clustering round."""
    import torch
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actions = 7 if eval_fn.algo == 'AC' else 5
    agents = [DDPG(actions, local_state_dim=eval_fn.data['x'].shape[1] + 2, discount=config['gamma'], tau=config['tau'], learning_rate=config['eta'], expl_noise=config['exploration_noise']) for _ in eval_fn.spaces]
    buffers = [ReplayBuffer(actions, max_size=config['replay_capacity']) for _ in agents]
    episodes = [[] for _ in agents]
    layer_bounds = [None for _ in agents]
    restarts = [False for _ in agents]
    diagnostics = dict(stop_transitions=0, bump_transitions=0, resets_without_fit=0, exploration_fallbacks=0, scale_terminal_transitions=0)
    eval_fn.diagnostics['rl'] = diagnostics

    def flush(i, final=None):
        pending = episodes[i]
        if not pending:
            return
        final = pending[-1][3] if final is None else final
        post = final
        for state, values, next_state, reward, done in reversed(pending):
            post = max(post, reward)
            buffers[i].add(state, values, next_state, 0.2 * final + 0.8 * post, done)
        pending.clear()
    candidate = [s.initial.copy() for s in eval_fn.spaces]
    eval_fn(candidate)
    while len(eval_fn.rows) < budget:
        tick = len(eval_fn.rows)
        layer = min(config['L'] - 1, tick // config['T_max'])
        proposed, transitions = ([], [])
        for i, (space, policy, replay) in enumerate(zip(eval_fn.spaces, agents, buffers)):
            steps = np.array([config['scale_steps'][layer], 1])
            if eval_fn.algo == 'DBSCAN':
                width = int(space.bounds[1, 1] - space.bounds[1, 0])
                steps[1] = [max(1, round(width / 5)), max(1, round(width / 25)), 1][layer]
            if tick in [1, config['T_max'], 2 * config['T_max']]:
                center = space.best_p
                layer_bounds[i] = np.array([[max(lo, p - config['scale_radii'][layer] * step), min(hi, p + config['scale_radii'][layer] * step)] for p, step, (lo, hi) in zip(center, steps, space.bounds)])
                if eval_fn.algo == 'AC':
                    layer_bounds[i][1] = space.bounds[1]
                restarts[i] = True
            local_bounds = layer_bounds[i]
            if restarts[i]:
                space.restore_best()
                diagnostics['resets_without_fit'] += 1
                restarts[i] = False
            transition = p = None
            for attempt in range(config['max_action_attempts']):
                state = eval_fn.state(i, space.last_p, local_bounds)
                if replay.size >= config['replay_min_size'] and policy.total_iteration < config['update_budget_multiplier'] * budget:
                    policy.learn(replay, batch_size=config['batch_size'])
                raw = policy.select_action(state)
                if np.any(raw < 0) or np.any(raw > policy.actor.max_action):
                    raise ArithmeticError('Unexpected DDPG Actor output range')
                values = np.clip(raw + rng.normal(0, policy.expl_noise, actions), 0, policy.actor.max_action)
                action = int(np.argmax(values))
                if action == actions - 1:
                    reward = space.last_score
                    flush(i, reward)
                    replay.add(state, values, state, reward, 1.0)
                    diagnostics['stop_transitions'] += 1
                    space.restore_best()
                    diagnostics['resets_without_fit'] += 1
                    continue
                p = space.last_p.copy()
                if eval_fn.algo == 'AC' and action >= 2:
                    p[1] = action - 2
                else:
                    p[action // 2] += -steps[action // 2] if action % 2 == 0 else steps[action // 2]
                bump = bool(np.any((p < local_bounds[:, 0]) | (p > local_bounds[:, 1])))
                p = np.clip(p, local_bounds[:, 0], local_bounds[:, 1])
                if tuple(p) in space.seen:
                    if bump:
                        flush(i, space.last_score)
                        replay.add(state, values, state, space.last_score, 1.0)
                        diagnostics['bump_transitions'] += 1
                    space.restore_best()
                    diagnostics['resets_without_fit'] += 1
                    p = None
                    continue
                transition = (state, values, local_bounds.copy(), bump)
                break
            if p is None:
                diagnostics['exploration_fallbacks'] += 1
                for low, high in [local_bounds.T, space.bounds.T]:
                    remaining = [point for point in itertools.product(range(int(low[0]), int(high[0]) + 1), range(int(low[1]), int(high[1]) + 1)) if point not in space.seen]
                    if remaining:
                        p = np.asarray(remaining[rng.integers(len(remaining))])
                        break
            proposed.append(p)
            transitions.append(transition)
        eval_fn(proposed)
        for i, transition in enumerate(transitions):
            if transition is None:
                continue
            state, action_values, local_bounds, bump = transition
            space = eval_fn.spaces[i]
            next_state = eval_fn.state(i, space.last_p, local_bounds)
            done = float(bump or tick % config['T_max'] == config['T_max'] - 1 or len(eval_fn.rows) == budget)
            episodes[i].append((state, action_values, next_state, space.last_score, done))
            if tick % config['T_max'] == config['T_max'] - 1:
                diagnostics['scale_terminal_transitions'] += 1
            if done:
                flush(i)
                restarts[i] = True
        if tick % config['T_max'] == config['T_max'] - 1 or len(eval_fn.rows) == budget:
            for i in range(len(agents)):
                if episodes[i]:
                    last = episodes[i][-1]
                    episodes[i][-1] = (*last[:-1], 1.0)
                    flush(i)
    diagnostics.update(actor_updates=[p.actor_iterations for p in agents], replay_sizes=[b.size for b in buffers])
