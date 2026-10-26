import itertools
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np

from .polytope import hyperrectangles_iscontained_multi, hyperrectangles_isdisjoint_multi

EPS = 1e-4

logger = logging.getLogger(__name__)


@jax.jit
def meshgrid_jax(points, size):
    '''
    Set rectangular grid.

    :param points: Center points per dimension (list or arrays).
    :param size: Number of cells per dimension (list of ints).
    :return: Grid as 2D array.
    '''

    meshgrid = jnp.asarray(jnp.meshgrid(*points, indexing='ij'))
    grid = jnp.reshape(meshgrid, (len(size), -1)).T

    return grid


def define_grid_jax(low, high, size):
    '''
    Define a grid of the specified size, covering the box [low,high].

    :param low: Lower bound of the box to cover (array).
    :param high: Upper bound of the box to cover (array).
    :param size: Number of cells per dimension (list of ints).
    :return:
    '''
    points = [np.linspace(low[i], high[i], size[i]) for i in range(len(size))]
    grid = meshgrid_jax(points, size)

    return grid


# Jitted vmapped kernels used during partition construction. Defined once at module level so the
# compilation cache is shared across every partition instance (re-wrapping them inside __init__ would
# force a fresh trace/compile each time).
vmap_hyperrectangles_iscontained = jax.jit(
    jax.vmap(hyperrectangles_iscontained_multi, in_axes=(0, 0, None, None), out_axes=0)
)
vmap_hyperrectangles_isdisjoint = jax.jit(
    jax.vmap(hyperrectangles_isdisjoint_multi, in_axes=(0, 0, None, None), out_axes=0)
)


def compute_linear_strides(number_per_dim):
    # Row-major strides to map an n-D grid index [i0, ..., in-1] to a unique 1-D key.
    number_per_dim = np.asarray(number_per_dim, dtype=np.int64)
    strides = np.ones_like(number_per_dim, dtype=np.int64)
    if len(number_per_dim) > 1:
        strides[:-1] = np.cumprod(number_per_dim[1:][::-1], dtype=np.int64)[::-1]
    return strides


def _compute_goal_regions(goal_regions, lower_bounds, upper_bounds, region_idxs, size):
    '''Boolean mask + index list of partition cells fully contained in any goal region.'''
    t = time.time()
    if len(goal_regions) > 0:
        # Check which regions (hyperrectangles) are contained in the goal regions (also hyperrectangles)
        goal_lbs = goal_regions[:, 0, :]
        goal_ubs = goal_regions[:, 1, :]

        # Inflate goal regions by tiny EPS to avoid numerical issues with cells that are exactly on the boundary of a goal region.
        goal_regions_bools = vmap_hyperrectangles_iscontained(
            lower_bounds, upper_bounds, goal_lbs - EPS, goal_ubs + EPS
        )
        goal_regions_idxs = region_idxs[goal_regions_bools]
    else:
        goal_regions_bools = jnp.full(size, False, dtype=bool)
        goal_regions_idxs = jnp.array([], dtype=int)
    logger.debug(f'- Goal regions defined (took {(time.time() - t):.3f} sec.)')

    goal = {
        'bools': goal_regions_bools,
        'idxs': goal_regions_idxs.tolist(),  # TODO: Set should be more efficient here
    }
    logger.debug(f"-- Number of goal regions: {len(goal['idxs'])}")
    return goal


def _compute_critical_regions(critical_regions, lower_bounds, upper_bounds, region_idxs, size):
    '''Boolean mask + index list of partition cells overlapping any critical (unsafe) region.'''
    t = time.time()
    if len(critical_regions) > 0:
        # Check which regions (hyperrectangles) are *not* disjoint from the critical regions (also hyperrectangles)
        critical_lbs = critical_regions[:, 0, :]
        critical_ubs = critical_regions[:, 1, :]

        # Deflate critical regions by tiny EPS to avoid numerical issues with cells that are exactly on the boundary of a critical region.
        critical_regions_bools = ~vmap_hyperrectangles_isdisjoint(
            lower_bounds, upper_bounds, critical_lbs + EPS, critical_ubs - EPS
        )
        critical_regions_idxs = region_idxs[critical_regions_bools]
    else:
        critical_regions_bools = jnp.full(size, False, dtype=bool)
        critical_regions_idxs = jnp.array([], dtype=int)
    logger.debug(f'- Critical regions defined (took {(time.time() - t):.3f} sec.)')

    critical = {
        'bools': critical_regions_bools,
        'idxs': critical_regions_idxs.tolist(),  # TODO: Set should be more efficient here
    }
    logger.debug(f"-- Number of critical regions: {len(critical['idxs'])}")
    return critical


class DensePartition(object):
    """
    Dense partition of a state space into hyperrectangular cells, all sharing one action set.

    Each cell is defined by its center and bounds. Cells are stored in row-major order, so the
    linear grid key of a cell is its state ID.
    """

    def __init__(self, model):
        logger.info('Define dense partition...')
        t_total = time.time()

        self.dimension = model.n
        self.wrap = np.asarray(model.wrap, dtype=bool)

        # Retrieve necessary data from the model object
        self.number_per_dim = model.partition['number_per_dim']
        # Host-side copy: grid_idx2state runs in plain Python, once per simulation step.
        self.grid_shape = tuple(int(n) for n in self.number_per_dim)
        partition_boundary = model.partition['boundary']
        self.boundary_lb = partition_boundary[0]
        self.boundary_ub = partition_boundary[1]

        # From the partition boundary, determine where the first grid centers are placed
        self.cell_width = (partition_boundary[1] - partition_boundary[0]) / self.number_per_dim
        lb_center = partition_boundary[0] + self.cell_width * 0.5

        # Unit-cube grid indices of the cells and their action vectors.
        # actions is (1, num_actions, dim), broadcast downstream.
        t = time.time()
        centers_unit, actions = self._cells_and_actions(model)

        # Unit-cube index tuple for each state (used to map a state ID back to grid coordinates).
        self.state_id2idx = centers_unit

        # Now scale the unit-cube partition to physical coordinates.
        centers_shifted = centers_unit * self.cell_width + lb_center

        region_idxs = jnp.arange(len(centers_shifted))
        lower_bounds = centers_shifted - self.cell_width / 2
        upper_bounds = centers_shifted + self.cell_width / 2

        logger.debug(f'- Grid points defined (took {(time.time() - t):.3f} sec.)')

        self.regions = {
            'centers': jnp.array(centers_shifted, dtype=float),
            'idxs': region_idxs,
            'lower_bounds': lower_bounds,
            'upper_bounds': upper_bounds,
            'actions': actions,
        }
        self.size = len(centers_shifted)

        # Also store the partition bounds per dimension
        idx_per_dim = [jnp.arange(num) for num in self.number_per_dim]
        centers_per_dim = [idx_per_dim[i] * self.cell_width[i] + lb_center[i] for i in range(self.dimension)]
        lower_bounds_per_dim = [jnp.array(centers_per_dim[i] - self.cell_width[i] / 2) for i in range(self.dimension)]
        upper_bounds_per_dim = [jnp.array(centers_per_dim[i] + self.cell_width[i] / 2) for i in range(self.dimension)]

        self.regions_per_dim = {
            'centers': centers_per_dim,
            'idxs': idx_per_dim,
            'lower_bounds': lower_bounds_per_dim,
            'upper_bounds': upper_bounds_per_dim,
        }

        self.goal = _compute_goal_regions(
            model.goal, self.regions['lower_bounds'], self.regions['upper_bounds'], region_idxs, self.size
        )
        self.critical = _compute_critical_regions(
            model.critical, self.regions['lower_bounds'], self.regions['upper_bounds'], region_idxs, self.size
        )

        logger.debug(f'Partitioning took {(time.time() - t_total):.3f} sec.')

        logger.info(f"(Number of states: {len(self.regions['idxs'])})")
        logger.info(f"(Number of actions: {actions.shape[1]})")
        print('')

    def x2state(self, x):
        '''
        Return the state ID for a given point x in the continuous state space.

        :param x: Point in the continuous state space.
        :return: (state ID, exists). exists is False (and the ID is the missing-state sentinel) when x
            is outside the partition boundary.
        '''
        # Discard points outside of partition
        in_partition = np.all((x >= self.boundary_lb) * (x <= self.boundary_ub))
        if not in_partition:
            return self.size, False

        # Normalize points to unit-cube grid indices
        x_norm = np.array(((x - self.boundary_lb) / (self.boundary_ub - self.boundary_lb) * self.number_per_dim) // 1, dtype=int)
        return self.grid_idx2state(x_norm)

    def grid_idx2state(self, grid_idx):
        '''Map a unit-cube grid index tuple to its (state ID, exists).'''
        
        key = 0
        for value, num in zip(grid_idx, self.grid_shape):
            value = int(value)
            if not 0 <= value < num:
                return self.size, False
            key = key * num + value

        # Cells are stored in key order, so the key is the state ID.
        return key, True

    def _cells_and_actions(self, model):
        # Full dense grid where each region is a unit cube.
        lb_unit = jnp.zeros(self.dimension, dtype=int)
        ub_unit = jnp.array(self.number_per_dim - 1, dtype=int)
        centers_unit = jnp.array(define_grid_jax(lb_unit, ub_unit, self.number_per_dim), dtype=int)

        # Discrete action grid: Cartesian product of the per-dimension action grids.
        discrete_actions_per_dimension = [
            np.linspace(model.uMin[i], model.uMax[i], num=model.num_actions[i])
            for i in range(len(model.num_actions))
        ]
        action_array = jnp.array(list(itertools.product(*discrete_actions_per_dimension)))
        # Store as (1, num_actions, action_dim) — broadcast in forward_reachability to avoid
        # materializing a (num_states, num_actions, action_dim) array for large rectangular partitions.
        actions = action_array[None, :, :].astype(float)
        return centers_unit, actions
