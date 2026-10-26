import logging
import time

from core.abstraction.imdp.forward_reachability import RectangularForward
from core.abstraction.imdp.odimdp import ODIMDP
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


if __name__ == '__main__':
    args = parse_arguments()
    stamp = configure_run(args)

    model, partition, odimdp = prepare_abstraction(args, stamp, 'ODIMDP', build_odimdp)

    julia_dir = args.root_dir / 'julia'
    odimdp.export_to_julia(julia_dir, model_name=args.model)

    s0 = odimdp.s_init
    log_abstraction_storage('odIMDP', odimdp)
    t = time.time()
    logger.info('=== odIMDP policy synthesis ===')
    run_julia_synthesis(julia_dir, threads=args.julia_threads)
    V, policy = read_julia_results(julia_dir, partition.number_per_dim)
    nr_states = len(V)

    logger.info('<<< Policy synthesis done (took %.3f sec.) >>>\n', time.time() - t)
    logger.info('Value in initial state s0=%d: %.6f\n', s0, V[s0])
    save_satprob(args, model, partition, V, s0)

    # %% Simulations and plots

    policy_inputs = extract_policy_inputs(args, partition, policy, nr_states)
    report(args, stamp, model, partition, V, policy, policy_inputs)

    finish(args)
