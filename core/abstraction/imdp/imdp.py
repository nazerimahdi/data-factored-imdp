import numpy as np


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

    def transition_bytes(self):
        """Return the bytes of the stored transition intervals and successor ids."""
        total = 0
        for s in self.P_full:
            total += self.P_full[s].nbytes + self.P_absorbing[s].nbytes + self.S_id[s].nbytes
        return total
