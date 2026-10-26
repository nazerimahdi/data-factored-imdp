"""Factored (orthogonally decoupled) IMDP over a grid partition."""

import numpy as np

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

    def transition_bytes(self):
        """Return the bytes of the stored marginal intervals and FRS offsets."""
        total = self.frs_idx_lb.nbytes
        for marginal in self.marginals:
            total += marginal.nbytes
        return total

    def export_to_julia(self, output_dir="julia", model_name="ODIMDP", epsilon=1e-6, time_horizon=None):
        """Write the odIMDP for IntervalMDP.jl synthesis."""
        return export_odimdp(self, self.partition, output_dir, model_name, epsilon, time_horizon)

