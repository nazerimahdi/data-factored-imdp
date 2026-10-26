"""PAC transition probability intervals: one interval per joint successor cell (n1 x ... x nd).

Samples are inflated via the Lipschitz matrix, counted against joint successor cells, and turned
into Clopper-Pearson PAC bounds. One joint sink per (cell, action) collects boxes leaving the FRS.
"""

import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from core.abstraction.imdp.forward_reachability import sample_next_states
from core.abstraction.imdp.probability_intervals import compute_cp_table
from core.abstraction.partition import compute_linear_strides
from core.utils import create_batches, wrap_diff

logger = logging.getLogger(__name__)


def _joint_counts(masks):
    """Number of sample boxes hitting each joint cell: sum_s prod_d masks[d][s, k_d], flattened row-major."""
    joint = jnp.ones((masks[0].shape[0], 1), dtype=bool)
    for mask in masks[:-1]:
        joint = (joint[:, :, None] & mask[:, None, :]).reshape(joint.shape[0], -1)
    counts = joint.T.astype(jnp.float64) @ masks[-1].astype(jnp.float64)  # avoids a (samples, n1*...*nd) array
    return jnp.round(counts).astype(jnp.int32).reshape(-1)


def _make_counts_kernel(step_fn, noise_sample_fn, num_samples, partition, lipschitz, max_slice):
    """JIT kernel: how many sample boxes fall in / overlap each joint candidate cell."""
    number_per_dim = jnp.asarray(partition.number_per_dim)
    cell_width = jnp.asarray(partition.cell_width)
    boundary_lb = jnp.asarray(partition.boundary_lb)
    boundary_ub = jnp.asarray(partition.boundary_ub)
    wrap = partition.wrap
    period = boundary_ub - boundary_lb
    number_per_dim_py = [int(n) for n in partition.number_per_dim]
    strides = compute_linear_strides(number_per_dim_py)  # row-major, matches partition.x2state

    def counts(state_min, state_max, action, idx_lb, rng):
        states, next_states = sample_next_states(step_fn, noise_sample_fn, num_samples,
                                                  state_min, state_max, action, rng)

        # every x in the cell maps into this box around its sampled next state
        inflation = jnp.dot(jnp.maximum(states - state_min, state_max - states), lipschitz.T)

        inside_all, overlap_all = [], []
        stays_all = jnp.ones(num_samples, dtype=bool)  # boxes inside the FRS
        succ = jnp.zeros((), dtype=jnp.int64)          # joint successor ids
        valid = jnp.ones((), dtype=bool)               # joint successor inside the grid
        for d, m in enumerate(max_slice):
            x_d = next_states[:, d]       # sample centers, shape (num_samples,)
            r_d = inflation[:, d]         # sample half-widths, shape (num_samples,)
            half_cell = cell_width[d] / 2

            # cells in the FRS
            cell_coords = idx_lb[d] + jnp.arange(m)
            cell_centers = (cell_coords + 0.5) * cell_width[d] + boundary_lb[d]

            # Distance from each sample center to each cell center
            dist = jnp.abs(wrap_diff(x_d[:, None] - cell_centers, period[d], wrap[d]))
            inside_all.append(dist + r_d[:, None] <= half_cell)   # sample box fully inside cell
            overlap_all.append(dist - r_d[:, None] <= half_cell)  # sample box overlaps cell

            # sink: inflated box out of the FRS
            slice_lb = idx_lb[d] * cell_width[d] + boundary_lb[d]
            slice_ub = slice_lb + m * cell_width[d]
            if not wrap[d]:
                slice_lb = jnp.maximum(slice_lb, boundary_lb[d])
                slice_ub = jnp.minimum(slice_ub, boundary_ub[d])
            slice_center = (slice_lb + slice_ub) / 2
            slice_halfwidth = (slice_ub - slice_lb) / 2

            slice_dist = jnp.abs(wrap_diff(x_d - slice_center, period[d], wrap[d]))
            leaves = slice_dist + r_d > slice_halfwidth  # per sample
            if wrap[d] and m >= number_per_dim_py[d]:
                leaves = jnp.zeros_like(leaves)  # slice covers the whole circle
            stays_all = stays_all & ~leaves

            # successor cell ids along d; wrapped, or clipped past the grid (marked invalid there)
            if wrap[d]:
                cells = cell_coords % number_per_dim[d]
            else:
                cells = jnp.minimum(cell_coords, number_per_dim[d] - 1)
            succ = succ[..., None] + cells * strides[d]
            valid = valid[..., None] & ((cell_coords < number_per_dim[d]) | wrap[d])

        inside = _joint_counts(inside_all)
        overlap = _joint_counts(overlap_all)
        leaves_all = jnp.sum(~stays_all)  # joint sink: box leaves the n-d FRS

        return inside, overlap, leaves_all, succ.reshape(-1), valid.reshape(-1)

    # vmap: actions innermost, cells outermost
    per_action = jax.vmap(counts, in_axes=(None, None, 0, 0, 0))
    return jax.jit(jax.vmap(per_action, in_axes=(0, 0, 0, 0, 0)))


def compute_joint_probability_intervals(args, model, partition, actions) -> tuple[dict, dict, dict, dict]:
    """Joint transitions per cell s: P_full[s], S_id[s], A_id[s], P_absorbing[s].

    P_full[s] has shape (num_actions, prod(max_slice), 2) over the successor ids S_id[s];
    P_absorbing[s] has shape (num_actions, 2) and holds the joint sink.
    """
    logger.info('=== Start joint transition probability intervals computation ===')
    t_start = time.time()

    num_cells = len(partition.regions['lower_bounds'])
    all_actions = partition.regions['actions']  # (1 or num_cells, num_actions, action_dim)
    num_actions = all_actions.shape[1]

    num_intervals = num_cells * num_actions * (int(np.prod(actions.max_slice)) + 1)
    beta_per_interval = args.pac_beta / num_intervals
    logger.info(f'Union bound over {num_intervals} intervals: per interval beta = {beta_per_interval:.3e}')
    cp_lb, cp_ub = compute_cp_table(args.num_samples, beta_per_interval)

    lipschitz = jnp.asarray(np.atleast_2d(model.lipschitz), dtype=jnp.float64)
    counts_kernel = _make_counts_kernel(model.step, model.noise.sample_jax, args.num_samples,
                                        partition, lipschitz, actions.max_slice)
    P_full, S_id, A_id, P_absorbing = {}, {}, {}, {}

    # same keys as compute_probability_intervals (see forward_reachability.py)
    rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), 1)
    starts, ends = create_batches(num_cells, args.batch_size)

    for start, end in tqdm(zip(starts, ends), total=len(starts), desc='Joint probability intervals'):
        batch_size = end - start
        rng, batch_rng = jax.random.split(rng)  # new keys per batch
        rngs = jax.random.split(batch_rng, batch_size * num_actions)
        rngs = rngs.reshape(batch_size, num_actions, 2)  # one key per (cell, action)
        action_batch = jnp.broadcast_to(all_actions, (batch_size, *all_actions.shape[1:]))

        inside, overlap, leaves, succ, valid = jax.device_get(counts_kernel(
            partition.regions['lower_bounds'][start:end], partition.regions['upper_bounds'][start:end],
            action_batch, actions.frs_idx_lb[start:end], rngs,
        ))

        # lower: boxes fully inside; upper: boxes overlap the cell
        lower = np.where(valid, cp_lb[inside], 0.0)
        upper = np.where(valid, cp_ub[overlap], 0.0)
        sink_upper = cp_ub[leaves]
        for s in range(start, end):
            i = s - start
            P_full[s] = np.stack([lower[i], upper[i]], axis=-1)
            S_id[s] = succ[i].astype(np.int32)
            A_id[s] = np.arange(num_actions, dtype=np.int32)  # actions map one-to-one
            P_absorbing[s] = np.stack([np.zeros(num_actions), sink_upper[i]], axis=-1)  # sink lower is 0

    logger.info(f'Joint probability intervals computed (took {time.time() - t_start:.3f} sec.)')
    return P_full, S_id, A_id, P_absorbing
