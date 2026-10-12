from benchmarks.models import VanDerPolDynamics
import jax.numpy as jnp
import numpy as np


class VanDerPol(VanDerPolDynamics):
    '''
    Van der Pol oscillator benchmark.
    '''

    def __init__(self, args):
        VanDerPolDynamics.__init__(self, args)

        self.plot_dimensions = [0, 1]

        self.set_spec()

    def set_spec(self):
        '''
        Set the abstraction parameters and the reach-avoid specification.
        '''
        self.partition = {}
        self.targets = {}

        # Control input limits and discrete actions
        self.uMin = [-1.0]
        self.uMax = [1.0]
        self.num_actions = [11]

        self.partition['boundary'] = np.array([[-4.0, -4.0], [4.0, 4.0]])
        self.partition['boundary_jnp'] = jnp.array(self.partition['boundary'])
        self.partition['number_per_dim'] = np.array([500, 500])

        # Reach region R
        self.goal = np.array([
            [[-1.4, -2.9], [-0.7, -2.0]]
        ], dtype=float)

        self.critical = np.array([], dtype=float)

        # Initial state
        self.x0 = np.array([1.5, 0.0])
