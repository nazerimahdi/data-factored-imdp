import sys

import numpy as np

from core.utils import deep_sizeof


class IMDP:
    def __init__(self, partition, states, x0, goal_regions, critical_regions, P_full, S_id, A_id, P_absorbing):
        self.partition = partition
        self.states = states
        self.goal_regions = goal_regions
        self.critical_regions = critical_regions
        self.P_full = P_full
        self.S_id = S_id
        self.A_id = A_id
        self.P_absorbing = P_absorbing
        self.s_init = partition.x2state(x0)[0]
        self.absorbing_state = np.max(self.states) + 1
        self.nr_states = len(self.states) + 1

    def transition_count(self):
        """Return the number of stored transition probability intervals."""
        arrays = (*self.P_full.values(), *self.P_absorbing.values())
        return sum(array.size // 2 for array in arrays)

    def estimated_memory_bytes(self):
        """Estimate transition storage assuming two Float64 values per interval."""
        return self.transition_count() * 2 * 8

    def storage_bytes(self):
        """Return the bytes occupied by the stored transition probability arrays."""
        arrays = (*self.P_full.values(), *self.P_absorbing.values())
        return sum(array.nbytes for array in arrays)

    def deep_size_bytes(self):
        """Return the recursive sys.getsizeof measurement of this object."""
        return deep_sizeof(self)
