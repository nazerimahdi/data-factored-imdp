import logging
import time

import jax

from core.abstraction.imdp.forward_reachability import RectangularForward
from core.abstraction.imdp.odimdp import ODIMDP
from core.abstraction.imdp.rvi_jax import RVI_JAX
from core.export.julia_export import read_julia_results, run_julia_synthesis
from core.abstraction.imdp.probability_intervals import compute_probability_intervals
from core.options import parse_arguments
from core.pipeline import (
    configure_run, extract_policy_inputs, finish, log_abstraction_storage, prepare_abstraction, report,
    save_satprob,
)

logger = logging.getLogger(__name__)


def build_odimdp(args, model, partition, s_init):
    actions = RectangularForward(args=args, partition=partition, model=model)
    marginals = compute_probability_intervals(args=args, model=model, partition=partition, actions=actions)
    return ODIMDP(
        partition=partition,
        x0=model.x0,
        marginals=marginals,
        frs_idx_lb=actions.frs_idx_lb,
        max_slice=actions.max_slice,
    )


def solve_imdp(args, imdp, s0):
    with jax.default_device(args.rvi_device):
        return RVI_JAX(
            args=args,
            imdp=imdp,
            s0=s0,
            max_iterations=10000,
            epsilon=1e-6,
            RND_SWEEPS=True,
            BATCH_SIZE=10000,
            policy_iteration=args.policy_iteration,
        )


if __name__ == '__main__':
    args = parse_arguments()
    stamp = configure_run(args)

    model, partition, odimdp = prepare_abstraction(args, stamp, 'ODIMDP', build_odimdp)

    julia_dir = args.root_dir / 'julia'
    odimdp.export_to_julia(julia_dir, model_name=args.model)

    s0 = odimdp.s_init
    t = time.time()
    log_abstraction_storage('odIMDP', odimdp)
    if args.solver == 'julia':
        logger.info('=== odIMDP policy synthesis ===')
        run_julia_synthesis(julia_dir, threads=args.julia_threads)
        V, policy = read_julia_results(julia_dir, partition.number_per_dim)
        nr_states = len(V)
    else:
        logger.info('=== IMDP policy synthesis (JAX) ===')
        imdp = odimdp.to_imdp()
        log_abstraction_storage('IMDP', imdp)
        V, policy = solve_imdp(args, imdp, s0)
        nr_states = imdp.nr_states
    
    logger.info('<<< Policy synthesis done (took %.3f sec.) >>>\n', time.time() - t)
    logger.info('Value in initial state s0=%d: %.6f\n', s0, V[s0])
    save_satprob(args, model, partition, V, s0)

    # %% Simulations and plots

    policy_inputs = extract_policy_inputs(args, partition, policy, nr_states)
    report(args, stamp, model, partition, V, policy, policy_inputs)

    finish(args)
