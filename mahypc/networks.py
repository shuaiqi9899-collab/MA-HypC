"""Shared attention encoder and circular replay buffer (adapted from AR-DBSCAN)."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AttentionEncoder(nn.Module):
    """Project global/regional features and reduce them without changing sum order.

    Projection names and registration order retain the existing state-dict and
    seeded initialization contract. Scores use the signed normalization,
    not softmax; changing that normalization would change the algorithm.
    """
    def __init__(self, global_state_dim, local_state_dim, device):
        super().__init__()
        self.W = nn.Linear(global_state_dim, 32)
        self.U = nn.Linear(local_state_dim, 32)
        self.att = nn.Linear(64, 1)
        self.device = device

    def encode_one(self, global_features, local_features):
        global_projection = self.W(global_features)
        regional_projection = self.U(torch.FloatTensor(local_features).to(self.device))
        repeated_global = global_projection.expand(
            regional_projection.shape[0] + 1, global_projection.shape[1])
        combined = torch.cat((global_projection, regional_projection))
        score_inputs = torch.cat((repeated_global, combined), dim=1)
        scores = F.leaky_relu(self.att(score_inputs))
        weights = torch.div(scores, torch.sum(scores))
        global_context = torch.mul(weights[0], global_projection)
        regional_context = torch.sum(
            torch.mul(weights[1:], regional_projection), 0).reshape(1, -1)
        return F.relu(torch.cat((global_context, regional_context), dim=1))

    def encode(self, global_batch, regional_batch):
        encoded = torch.zeros((global_batch.shape[0], 64))
        for row, (global_features, local_features) in enumerate(zip(global_batch, regional_batch)):
            encoded[row] = self.encode_one(global_features, local_features)
        return encoded

    def register_head(self, input_width, output_width):
        """Register each affine layer sequentially, preserving RNG consumption."""
        widths = (input_width, 256, 256, output_width)
        for number, (left, right) in enumerate(zip(widths, widths[1:]), start=1):
            self.add_module(f'l{number}', nn.Linear(left, right))

    def head(self, encoded):
        hidden = F.relu(self.l1(encoded))
        hidden = F.relu(self.l2(hidden))
        return self.l3(hidden)


class Actor(AttentionEncoder):
    """Continuous action scores over the shared attention representation."""
    def __init__(self, global_state_dim, local_state_dim, action_dim, max_action, device):
        super().__init__(global_state_dim, local_state_dim, device)
        self.register_head(64, action_dim)
        self.max_action = max_action

    def forward(self, global_states, local_states):
        logits = self.head(self.encode(global_states, local_states))
        return self.max_action * torch.sigmoid(logits)


class ReplayBuffer:
    """Circular column store with consistent dtypes and sample ordering."""
    _state_columns = ('global_state', 'local_state', 'next_global_state', 'next_local_state')
    _dense_columns = ('action', 'reward', 'not_done')

    def __init__(self, action_dim, max_size=int(1e6)):
        self.max_size = max_size
        self.ptr = self.size = 0
        self.device = torch.device('cpu')
        for column in self._state_columns:
            setattr(self, column, [[] for _ in range(max_size)])
        for column, width in zip(self._dense_columns, (action_dim, 1, 1)):
            setattr(self, column, np.zeros((max_size, width)))

    def add(self, states, action, next_states, reward, done):
        state_values = (states[0], states[1], next_states[0], next_states[1])
        for column, value in zip(self._state_columns, state_values):
            getattr(self, column)[self.ptr] = list(value)
        for column, value in zip(self._dense_columns, (action, reward, 1. - done)):
            getattr(self, column)[self.ptr] = value
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def _gather(self, column, indices):
        values = getattr(self, column)
        if column in ('local_state', 'next_local_state'):
            return [values[index] for index in indices]
        selected = values[indices] if isinstance(values, np.ndarray) else [values[index] for index in indices]
        return torch.FloatTensor(selected).to(self.device)

    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)
        order = ('global_state', 'local_state', 'action', 'next_global_state',
                 'next_local_state', 'reward', 'not_done')
        return tuple(self._gather(column, indices) for column in order)
