"""PAC transition probability intervals: one marginal interval set per state dimension.

Samples are inflated via the Lipschitz matrix, counted against successor cells, and turned
into Clopper-Pearson PAC bounds. Joint set = product of the marginals (independent noise per dim).
"""

import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.stats
from tqdm import tqdm

from core.abstraction.imdp.forward_reachability import sample_next_states
from core.utils import create_batches, wrap_diff

logger = logging.getLogger(__name__)


def compute_cp_table(num_samples: int, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Clopper-Pearson lookup table: binomial count k -> confidence bounds at level 1 - beta."""
    k = np.arange(num_samples + 1)
    cp_lb = np.zeros(num_samples + 1, dtype=np.float64)  # count 0 -> lower bound 0
    cp_ub = np.ones(num_samples + 1, dtype=np.float64)   # count N -> upper bound 1

    cp_lb[1:] = scipy.stats.beta.ppf(beta / 2.0, k[1:], num_samples - k[1:] + 1)          # lower quantile
    cp_ub[:-1] = scipy.stats.beta.ppf(1.0 - beta / 2.0, k[:-1] + 1, num_samples - k[:-1])  # upper quantile

    return cp_lb, cp_ub


def _make_counts_kernel(step_fn, noise_sample_fn, num_samples, partition, lipschitz, max_slice):
    """JIT kernel: per dimension, how many sample boxes fall in / overlap each candidate cell."""
    number_per_dim = jnp.asarray(partition.number_per_dim)
    cell_width = jnp.asarray(partition.cell_width)
    boundary_lb = jnp.asarray(partition.boundary_lb)
    boundary_ub = jnp.asarray(partition.boundary_ub)
    wrap = partition.wrap
    period = boundary_ub - boundary_lb
    number_per_dim_py = [int(n) for n in partition.number_per_dim]

    def counts(state_min, state_max, action, idx_lb, rng):
        states, next_states = sample_next_states(step_fn, noise_sample_fn, num_samples,
                                                  state_min, state_max, action, rng)

        # every x in the cell maps into this box around its sampled next state
        inflation = jnp.dot(jnp.maximum(states - state_min, state_max - states), lipschitz.T)

        inside_all, overlap_all, valid_all = [], [], []
        stays_all = jnp.ones(num_samples, dtype=bool)  # boxes inside the FRS
        for d, m in enumerate(max_slice):
            x_d = next_states[:, d]       # sample centers, shape (num_samples,)
            r_d = inflation[:, d]         # sample half-widths, shape (num_samples,)
            half_cell = cell_width[d] / 2

            # cells in the FRS
            cell_coords = idx_lb[d] + jnp.arange(m)
            cell_centers = (cell_coords + 0.5) * cell_width[d] + boundary_lb[d]
            valid = (cell_coords < number_per_dim[d]) | wrap[d]

            # Distance from each sample center to each cell center
            dist = jnp.abs(wrap_diff(x_d[:, None] - cell_centers, period[d], wrap[d]))
            inside = jnp.sum(dist + r_d[:, None] <= half_cell, axis=0, dtype=jnp.int32)    # sample box fully inside cell
            overlap = jnp.sum(dist - r_d[:, None] <= half_cell, axis=0, dtype=jnp.int32)  # sample box overlaps cell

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

            # Append sink state at index m
            inside_all.append(jnp.append(inside, 0))         # sink lower bound always zero
            overlap_all.append(jnp.append(overlap, jnp.sum(leaves, dtype=jnp.int32)))  # sink upper bound
            valid_all.append(jnp.append(valid, True))          

        overlap_all[-1] = overlap_all[-1].at[-1].set(jnp.sum(~stays_all, dtype=jnp.int32))  # last-dim sink: box leaves the n-d FRS

        return tuple(inside_all), tuple(overlap_all), tuple(valid_all)

    # vmap: actions innermost, cells outermost
    per_action = jax.vmap(counts, in_axes=(None, None, 0, 0, 0))
    return jax.jit(jax.vmap(per_action, in_axes=(0, 0, 0, 0, 0)))


def compute_probability_intervals(args, model, partition, actions) -> list[np.ndarray]:
    """One marginal array per dimension d of shape (num_cells, num_actions, max_slice[d] + 1, 2).

    Entry k < max_slice[d] is the cell actions.frs_idx_lb[..., d] + k; the last entry is the sink.
    """
    logger.info('=== Start transition probability intervals computation ===')
    t_start = time.time()

    num_cells = len(partition.regions['lower_bounds'])
    all_actions = partition.regions['actions']  # (1 or num_cells, num_actions, action_dim)
    num_actions = all_actions.shape[1]
    dim = partition.dimension

    num_intervals = num_cells * num_actions * (sum(m + 1 for m in actions.max_slice))
    beta_per_interval = args.pac_beta / num_intervals
    logger.info(f'Union bound over {num_intervals} intervals: per interval beta = {beta_per_interval:.3e}')
    cp_lb, cp_ub = compute_cp_table(args.num_samples, beta_per_interval)

    lipschitz = jnp.asarray(np.atleast_2d(model.lipschitz), dtype=jnp.float64)
    counts_kernel = _make_counts_kernel(model.step, model.noise.sample_jax, args.num_samples,
                                        partition, lipschitz, actions.max_slice)
    marginals = [np.zeros((num_cells, num_actions, m + 1, 2), dtype=np.float64) for m in actions.max_slice]

    # new samples independent of the ones that picked the FRS slice (see forward_reachability.py)
    rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), 1)
    # A key per state-action independent of the batch size
    all_rngs = jax.random.split(rng, num_cells * num_actions).reshape(num_cells, num_actions, 2)
    starts, ends = create_batches(num_cells, args.batch_size)

    for start, end in tqdm(zip(starts, ends), total=len(starts), desc='Probability intervals'):
        batch_size = end - start
        rngs = all_rngs[start:end]
        action_batch = jnp.broadcast_to(all_actions, (batch_size, *all_actions.shape[1:]))

        inside, overlap, valid = jax.device_get(counts_kernel(
            partition.regions['lower_bounds'][start:end], partition.regions['upper_bounds'][start:end],
            action_batch, actions.frs_idx_lb[start:end], rngs,
        ))

        last = dim - 1  # the last dimension holds the joint sink
        stay_lbs = []
        for d in range(dim):
            # lower: boxes fully inside; upper: boxes overlap the cell
            marginals[d][start:end, :, :, 0] = np.where(valid[d], cp_lb[inside[d]], 0.0)
            upper = np.where(valid[d], cp_ub[overlap[d]], 0.0)
            if d != last:
                stay_lb = 1.0 - upper[..., -1:]
                safe_stay_lb = np.maximum(stay_lb, 1e-12)
                upper = np.minimum(1.0, upper / safe_stay_lb)
                upper[..., -1] = 0.0
                stay_lbs.append(stay_lb)
            marginals[d][start:end, :, :, 1] = upper

        # scale the last-dim lower bounds after they are written
        for stay_lb in stay_lbs:
            marginals[last][start:end, :, :-1, 0] *= stay_lb

    logger.info(f'Probability intervals computed (took {time.time() - t_start:.3f} sec.)')
    return marginals
