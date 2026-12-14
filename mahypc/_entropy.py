"""Directed structural entropy scoring and propagation (adapted from silearn)."""
from dataclasses import dataclass
import math
import torch
from torch_scatter import scatter_max


def scatter_sum(src, idx, clip_length=0):
    """Accumulate in the same order for scalar or vector-valued edge columns."""
    length = torch.max(idx) + 1 if clip_length == 0 else clip_length
    shape = list(src.shape)
    shape[0] = length
    destination = torch.zeros(shape, dtype=src.dtype, device=src.device)
    index = idx if src.ndim == 1 else idx.unsqueeze(-1).expand_as(src)
    return destination.scatter_add_(0, index, src)


def _log_floor(dtype):
    return {torch.float64: 1e-306, torch.float32: 1e-36,
            torch.bfloat16: 1e-36, torch.float16: 1e-7}.get(dtype, 1e-36)


def _entropy_value(probability, reference):
    logarithm = torch.log2(torch.clip(reference, min=_log_floor(probability.dtype)))
    return -probability * logarithm


def uncertainty(probability):
    return -torch.log2(torch.clip(probability, min=_log_floor(probability.dtype)))


class GraphSparse:
    """Keep edge columns together and vertex masses separate from partitions."""
    def __init__(self, edges, p, dist=None, n_vertices=None):
        self._edge_data = (edges, p)
        self._vertex_mass = dist
        self.n_vertices = (dist.shape[-1]
                           if n_vertices is None and dist is not None else n_vertices)

    @property
    def device(self):
        return self._edge_data[0].device

    @property
    def num_vertices(self):
        return self.n_vertices

    @property
    def edges(self):
        return self._edge_data

    @property
    def stationary_dist(self):
        return self._vertex_mass


class Partitioning:
    """Partition membership and all requested entropy reductions in one place."""
    def __init__(self, g, init_parition):
        self.graph, self.node_id = g, init_parition

    def uncertainty(self, es, et, p):
        vertex_mass = self.graph.stationary_dist[es]
        source_module = self.node_id[es]
        target_module = self.node_id[et]
        module_mass = scatter_sum(self.graph.stationary_dist, self.node_id)
        source_mass = module_mass[source_module]
        return (uncertainty(vertex_mass / source_mass)
                + (source_module != target_module) * uncertainty(source_mass / module_mass.sum()))

    def structural_entropy(self, reduction='vertex', norm=False):
        edges, probability = self.graph.edges
        source, target = edges[:, 0], edges[:, 1]
        vertex_mass = self.graph.stationary_dist[source]
        values = probability * self.uncertainty(source, target, probability)
        if norm:
            values = values / _entropy_value(vertex_mass, vertex_mass)
        if reduction == 'sum':
            return values.sum()
        if reduction == 'vertex':
            return scatter_sum(values, target)
        if reduction == 'module':
            return scatter_sum(values, self.node_id[target])
        return values


def _edge_groups(edges):
    max_target = int(edges[:, 1].max() + 1)
    shift = max(0, max_target).bit_length()
    codes = (edges[:, 0] << shift) + edges[:, 1]
    return torch.unique(codes, return_inverse=True, return_counts=True)


def _combine_edges(edges, columns):
    _, group, _ = _edge_groups(edges)
    shape = (group.max() + 1, edges.shape[1])
    target = torch.zeros(size=shape, dtype=edges.dtype, device=edges.device)
    reduced = target.scatter(0, group.reshape(-1, 1).repeat((1, 2)), edges)
    return (reduced, *(scatter_sum(column, group) for column in columns))


def _merge_information(weights, mass_pairs, log_total):
    """Score original edges before self-loop contraction has occurred."""
    gains = weights * (log_total - torch.log2(mass_pairs[:, 0] + mass_pairs[:, 1]))
    return gains, gains >= torch.median(gains[gains > 0])


def _loop_information(edges, weights, mass_pairs, log_total):
    """Retain the source order of the three signed log-volume terms."""
    crossing = scatter_sum(weights * (edges[:, 0] != edges[:, 1]),
                           edges[:, 1], clip_length=torch.max(edges) + 1)[edges]
    combined_mass = mass_pairs.sum(dim=1)
    internal = mass_pairs - crossing
    volume_term = (internal[:, 0] * torch.log2(mass_pairs[:, 0])
                   + internal[:, 1] * torch.log2(mass_pairs[:, 1])
                   - (internal[:, 0] + internal[:, 1]) * torch.log2(combined_mass))
    edge_term = 2 * weights * (log_total - torch.log2(combined_mass))
    return volume_term + edge_term


def _rank_pairs(edges, gains, allowed, mass_pairs, merge_all, max_count, bidirectional):
    source, target = edges[:, 0], edges[:, 1]
    source_hash = source * 10007 // 1009
    target_hash = target * 10007 // 1009
    direction = torch.logical_or(
        mass_pairs[:, 0] < mass_pairs[:, 1],
        torch.logical_and(mass_pairs[:, 0] == mass_pairs[:, 1], source_hash < target_hash))
    accepted = torch.logical_and(allowed, direction)
    if not torch.any(accepted):
        return None
    if not merge_all:
        gains = gains * (1.0 + 1e-6 * source_hash * 1e-6 * target_hash)
    source, target, gains = source[accepted], target[accepted], gains[accepted]
    _, chosen = scatter_max(gains, source)
    chosen = chosen[chosen < gains.shape[0]]
    count = int(chosen.shape[0])
    if count == 0:
        return None
    if count > max_count and bidirectional:
        source, target, gains = source[chosen], target[chosen], gains[chosen]
        _, chosen = scatter_max(gains, target)
        chosen = chosen[chosen < gains.shape[0]]
        count = int(chosen.shape[0])
    if count > max_count:
        _, order = torch.sort(gains[chosen], descending=True)
        chosen = chosen[order[:max_count]]
        count = max_count
    return source[chosen], target[chosen], count


def _membership_transform(edges, source, target, count, device):
    transform = torch.arange(edges.max() + 1, device=device)
    transform[source] = transform[target]
    for _ in range(int(math.log2(count + 2))):
        transform[source] = transform[transform[source]]
    return torch.unique(transform, return_inverse=True)[1]


@dataclass
class OperatorPropagation:
    """Coordinate edge scoring, stable pair selection and graph contraction."""
    enc: Partitioning

    @staticmethod
    def reduction_edge(edges, edge_transform, *weights):
        shape = (edge_transform.max() + 1, edges.shape[1])
        destination = torch.zeros(size=shape, dtype=edges.dtype, device=edges.device)
        reduced = destination.scatter(0, edge_transform.reshape(-1, 1).repeat((1, 2)), edges)
        return (reduced, *(scatter_sum(weight, edge_transform) for weight in weights))

    @staticmethod
    def get_edge_transform(edges, identical_flag=False):
        _, groups, counts = _edge_groups(edges)
        return (groups, counts[groups] != 1) if identical_flag else groups

    @staticmethod
    def sum_up_multi_edge(edges, *weights, operation_ptrs=None):
        if operation_ptrs is None:
            return _combine_edges(edges, weights)
        subset = _combine_edges(edges[operation_ptrs], [weight[operation_ptrs] for weight in weights])
        length = subset[0].shape[0]
        # Preserve the source advanced-index update semantics for this optional
        # API branch; the standard full-edge contraction uses the branch above.
        edges[operation_ptrs][:length] = subset[0]
        result = [edges]
        for destination, reduced in zip(weights, subset[1:]):
            destination[operation_ptrs][:length] = reduced
            destination[operation_ptrs][length:] = 0
            result.append(destination)
        return result

    def _initial_edges(self, re_compute, adj_cover):
        edges, weights = self.enc.graph.edges
        vertices = self.enc.graph.num_vertices
        history = []
        if re_compute is not True:
            membership = self.enc.node_id
            edges = membership[edges]
            if adj_cover is None:
                edges, weights = self.sum_up_multi_edge(edges, weights)
            else:
                edges, weights, adj_cover = self.sum_up_multi_edge(edges, weights, adj_cover)
            vertices = edges.max() + 1
            history.append(membership)
        return edges, weights, adj_cover, vertices, history

    def _contract(self, edges, weights, cover, transform):
        mapped = transform[edges]
        if cover is None:
            reduced, weights = self.sum_up_multi_edge(mapped, weights)
            return reduced, weights, None
        return self.sum_up_multi_edge(mapped, weights, cover)

    def perform(self, p=1.0, ter=0, contains_self_loops=None, adj_cover=None,
                min_com=1, max_com=math.inf, di_max=False, srt_M=False,
                f_hyper_edge=None, m_scale=None, re_compute=True):
        assert 1 <= min_com <= max_com
        assert 0.0 <= p <= 1.0
        original_edges, original_weights = self.enc.graph.edges
        self._log2m = torch.log2(original_weights.sum())
        if m_scale is not None:
            self._log2m += m_scale
        if contains_self_loops is None:
            contains_self_loops = bool((original_edges[:, 0] == original_edges[:, 1]).any())
        edges, weights, cover, vertices, history = self._initial_edges(re_compute, adj_cover)
        operated, merge_all, cached = math.inf, False, False
        mass_pairs = loop_gains = None
        while operated > ter or not merge_all:
            limit = math.ceil((vertices - min_com) * p)
            if operated <= ter + 1:
                merge_all = True
            if not cached:
                mass = scatter_sum(weights, edges[:, 1], clip_length=torch.max(edges) + 1).reshape(-1)
                mass_pairs = mass[edges]
            if contains_self_loops:
                if not cached:
                    loop_gains = _loop_information(edges, weights, mass_pairs, self._log2m)
                gains, allowed = loop_gains, loop_gains > 0
                if not torch.any(allowed):
                    break
                if not merge_all:
                    allowed = gains >= torch.median(gains[allowed])
            else:
                gains, allowed = _merge_information(weights, mass_pairs, self._log2m)
            cached = True
            if cover is not None:
                allowed = torch.logical_and(allowed, cover > 0)
            pairs = _rank_pairs(edges, gains, allowed, mass_pairs, merge_all, limit, di_max)
            if pairs is None:
                operated = 0
                continue
            source, target, operated = pairs
            vertices -= operated
            transform = _membership_transform(edges, source, target, operated, self.enc.graph.device)
            history.append(transform)
            if self.enc.graph.num_vertices - operated == min_com:
                break
            edges, weights, cover = self._contract(edges, weights, cover, transform)
            cached, contains_self_loops = False, True
        if not history:
            self.enc.node_id = torch.arange(self.enc.graph.num_vertices, device=self.enc.graph.device)
            return
        membership = history[-1]
        for previous in reversed(history[:-1]):
            membership = membership[previous]
        self.enc.node_id = membership
