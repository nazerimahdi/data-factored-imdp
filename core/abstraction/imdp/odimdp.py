"""Factored (orthogonally decoupled) IMDP over a grid partition."""

import numpy as np

from core.abstraction.imdp.imdp import IMDP
from core.utils import deep_sizeof
from core.abstraction.partition import compute_linear_strides
from core.export.julia_export import export_odimdp


class ODIMDP:
    def __init__(self, partition, x0, marginals, frs_idx_lb, max_slice):
        self.partition = partition
        self.x0 = x0
        # marginals[d]: (cells, actions, max_slice[d] + 1, 2) of [lb, ub] probabilities
        self.marginals = marginals
        # entry k < max_slice[d] is cell frs_idx_lb[..., d] + k; the last entry is the sink
        self.frs_idx_lb = frs_idx_lb       # (cells, actions, dim): first cell of each FRS
        self.max_slice = tuple(max_slice)  # FRS span per dimension
        self.goal_regions = np.asarray(partition.goal['bools'])
        self.critical_regions = np.asarray(partition.critical['bools'])
        self.s_init = partition.x2state(x0)[0]

    def transition_count(self):
        """Return the number of stored transition probability intervals."""
        return sum(marginal.size // 2 for marginal in self.marginals)

    def estimated_memory_bytes(self):
        """Estimate transition storage assuming two Float64 values per interval."""
        return self.transition_count() * 2 * 8

    def storage_bytes(self):
        """Return the bytes occupied by the stored transition probability arrays."""
        return sum(marginal.nbytes for marginal in self.marginals)

    def deep_size_bytes(self):
        """Return the recursive sys.getsizeof measurement of this object."""
        return deep_sizeof(self)

    def export_to_julia(self, output_dir="julia", model_name="ODIMDP", epsilon=1e-6, time_horizon=None):
        """Write the odIMDP for IntervalMDP.jl synthesis."""
        return export_odimdp(self, self.partition, output_dir, model_name, epsilon, time_horizon)

    def to_imdp(self, float_dtype=np.float32) -> IMDP:
        """Multiply the marginals into a joint IMDP (its intervals contain the product set)."""
        dims = np.asarray(self.partition.number_per_dim)
        strides = compute_linear_strides(dims)  # row-major, matches partition.x2state
        num_cells, num_actions = self.marginals[0].shape[:2]

        P_full, S_id, A_id, P_absorbing = {}, {}, {}, {}
        for s in range(num_cells):
            lb, ub, succ = self._joint_successors(s, num_actions, dims, strides)
            sink_ub = self._sink_upper(s)  # the sink lower is 0 in every dimension

            # flatten the successor tuple grid per action
            P_full[s] = np.stack([lb, ub], axis=-1).astype(float_dtype)
            S_id[s] = succ.astype(np.int32)
            A_id[s] = np.arange(num_actions, dtype=np.int32)  # actions map one-to-one
            P_absorbing[s] = np.stack([np.zeros(num_actions), sink_ub], axis=-1).astype(float_dtype)

        return IMDP(
            partition=self.partition,
            states=np.array(self.partition.regions['idxs']),
            x0=self.x0,
            goal_regions=self.goal_regions,
            critical_regions=self.critical_regions,
            P_full=P_full,
            S_id=S_id,
            A_id=A_id,
            P_absorbing=P_absorbing,
        )

    def _joint_successors(self, s, num_actions, dims, strides):
        """Bounds and state ids of cell s over all successor tuples, flattened per action."""
        dim = len(self.max_slice)
        lb = np.ones((num_actions, *self.max_slice))  # joint lower starts at 1
        ub = np.ones_like(lb)
        succ = np.zeros_like(lb, dtype=np.int64)

        for d, m in enumerate(self.max_slice):
            # broadcast the dim-d slice on axis 1 + d of the joint tuple grid
            bshape = [num_actions] + [1] * dim
            bshape[1 + d] = m
            lb = lb * self.marginals[d][s, :, :m, 0].reshape(bshape)
            ub = ub * self.marginals[d][s, :, :m, 1].reshape(bshape)
            # successor cell ids along d; wrapped, or clipped past the grid (their upper is 0 there)
            cells = self.frs_idx_lb[s, :, d, None] + np.arange(m)
            cells = cells % dims[d] if self.partition.wrap[d] else np.minimum(cells, dims[d] - 1)
            succ = succ + (cells * strides[d]).reshape(bshape)

        return lb.reshape(num_actions, -1), ub.reshape(num_actions, -1), succ.reshape(num_actions, -1)

    def _sink_upper(self, s):
        """Upper bound that some dimension left its slice: 1 - prod_d (1 - sink_ub_d)."""
        stay = [1 - self.marginals[d][s, :, -1, 1] for d in range(len(self.max_slice))]
        return 1 - np.prod(stay, axis=0)
