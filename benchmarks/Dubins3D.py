
from benchmarks.models import DubinsDynamics3D
import jax.numpy as jnp
import numpy as np



def wrap_theta(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


class Dubins3D(DubinsDynamics3D):
    '''
    Simplified version of the Dubin's vehicle benchmark, with a 3D state space and a 2D control input space.
    '''

    def __init__(self, args):
        DubinsDynamics3D.__init__(self, args)
        
        self.plot_dimensions = [0, 1]

        self.set_spec()

    def set_spec(self):
        '''
        Set the abstraction parameters and the reach-avoid specification.
        '''

        self.partition = {}
        self.targets = {}

        # Authority limit for the control u, both positive and negative
        self.uMin = [-0.50 * np.pi, -1]
        self.uMax = [0.50 * np.pi, 1]
        self.num_actions = [3, 3]

        self.partition['boundary'] = np.array([[0, 0, -np.pi], [10, 10, np.pi]])
        self.partition['boundary_jnp'] = jnp.array(self.partition['boundary'])
        self.partition['number_per_dim'] = np.array([50, 50, 50])

        self.goal = np.array([
            [[8, 8, -np.pi], [10, 10, np.pi]]
        ], dtype=float)

        self.critical = np.array([
            # Two walls with gaps on opposite sides, forcing an S-shaped path
            [[2.6, 0, -np.pi], [3.6, 7, np.pi]],   # wall from the bottom, gap at the top
            [[6, 3, -np.pi], [7, 10, np.pi]],      # wall from the top, gap at the bottom
        ], dtype=float)

        self.x0 = np.array([0.5, 0.5, 0])

        return
