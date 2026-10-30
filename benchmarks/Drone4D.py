from benchmarks.models import DroneDynamics
import jax.numpy as jnp
import numpy as np


class Drone4D(DroneDynamics):
    '''
    Drone benchmark, with a 4D state space and a 2D control input space.
    '''

    def __init__(self, args):
        DroneDynamics.__init__(self, args)

        # Quadratic drag coefficient on velocity (keep damping * v_max <= 1 so abs(A) stays a valid Lipschitz bound)
        self.damping = 0.1

        self.plot_dimensions = [0, 2]

        self.set_spec()

    def step(self, state, action, noise):
        state_next = jnp.dot(self.A, state) + jnp.dot(self.B, action) + noise

        # Quadratic drag opposing the current velocity
        state_next = state_next.at[1::2].add(-self.damping * state[1::2] * jnp.abs(state[1::2]))
        state_next = state_next.at[1::2].set(jnp.clip(state_next[1::2], self.v_min + 1e-4, self.v_max - 1e-4))

        return state_next

    def set_spec(self):
        '''
        Set the abstraction parameters and the reach-avoid specification.
        '''

        self.partition = {}
        self.targets = {}

        # Authority limit for the control u, both positive and negative
        self.uMin = [-1, -1]
        self.uMax = [1 ,1]
        self.num_actions = [3, 3]

        v_min = self.v_min
        v_max = self.v_max

        self.partition['boundary'] = np.array([[0.0, v_min, 0.0, v_min], [10.0, v_max, 10.0, v_max]])
        self.partition['boundary_jnp'] = jnp.array(self.partition['boundary'])
        self.partition['number_per_dim'] = np.array([30, 30, 30, 30])

        self.goal = np.array([
            [[7.0, v_min, 7.0, v_min], [18.0, v_max, 18.0, v_max]]
        ], dtype=float)

        self.critical = np.array([
            # [[4.5, v_min, 4.5, v_min], [5.5, v_max, 5.5, v_max]]
        ], dtype=float)

        self.x0 = np.array([0.01, 0.01, 0.01, 0.01])

        return