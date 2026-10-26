import logging
import time

import jax
import numpy as np

from core.abstraction.imdp.forward_reachability import RectangularForward
from core.abstraction.imdp.imdp import IMDP
from core.abstraction.imdp.rvi_jax import RVI_JAX
from core.abstraction.imdp.joint_intervals import compute_joint_probability_intervals
from core.options import parse_arguments
from core.pipeline import (
    configure_run, extract_policy_inputs, finish, log_abstraction_storage, prepare_abstraction, report,
    save_satprob,
)

logger = logging.getLogger(__name__)


def build_imdp(args, model, partition, s_init):
    actions = RectangularForward(args=args, partition=partition, model=model)
    P_full, S_id, A_id, P_absorbing = compute_joint_probability_intervals(
        args=args, model=model, partition=partition, actions=actions)
    return IMDP(
        partition=partition,
        states=np.array(partition.regions['idxs']),
        x0=model.x0,
        goal_regions=np.asarray(partition.goal['bools']),
        critical_regions=np.asarray(partition.critical['bools']),
        P_full=P_full,
        S_id=S_id,
        A_id=A_id,
        P_absorbing=P_absorbing,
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

    model, partition, imdp = prepare_abstraction(args, stamp, 'IMDP', build_imdp)

    s0 = imdp.s_init
    log_abstraction_storage('IMDP', imdp)
    t = time.time()
    logger.info('=== IMDP policy synthesis (JAX) ===')
    V, policy = solve_imdp(args, imdp, s0)
    nr_states = imdp.nr_states

    logger.info('<<< Policy synthesis done (took %.3f sec.) >>>\n', time.time() - t)
    logger.info('Value in initial state s0=%d: %.6f\n', s0, V[s0])
    save_satprob(args, model, partition, V, s0)

    # %% Simulations and plots

    policy_inputs = extract_policy_inputs(args, partition, policy, nr_states)
    report(args, stamp, model, partition, V, policy, policy_inputs)

    finish(args)
