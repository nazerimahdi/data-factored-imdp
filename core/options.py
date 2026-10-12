import argparse


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('Expected a positive integer.')
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError('Expected a value in [0, 1].')
    return parsed


def parse_arguments(argv=None):
    '''
    Function to parse arguments provided

    :return: Object with all arguments
    '''

    # Options
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, perform additional checks to debug python")
    parser.add_argument('--seed', type=int, default=0,
                        help="Seed for random number generators (Jax, Numpy)")
    parser.add_argument('--satprob', type=_probability, default=1,
                        help="Lower bound on the satisfaction probability to synthesize a policy for. Once the value "
                             "in the initial state reaches this bound, policy improvement stops and the current "
                             "policy is only evaluated until convergence; synthesis is not aborted, so the reported "
                             "value typically ends up above the bound. Applies to robust policy iteration only, so "
                             "it has no effect with --no-policy_iteration.")

    parser.add_argument('--model', type=str, default='',
                        help="Benchmark model to run")
    parser.add_argument('--model_version', type=int, default=0,
                        help="Version of the model to use (optinal; 0 by default)")
    parser.add_argument('--noise_distr', type=str, default='triangular', choices=['gaussian', 'normal', 'triangular'], # 'normal' is alias for 'gaussian'
                        help="Noise distribution type to use ('normal' is treated as 'gaussian')")
    
    parser.add_argument('--gpu', action=argparse.BooleanOptionalAction, default=False,
                        help="If true, run on GPU. Otherwise, run on CPU")
    parser.add_argument('--gpu_rvi', action=argparse.BooleanOptionalAction, default=False,
                        help="If true, run RVI on GPU. Otherwise, run on CPU")
    
    parser.add_argument('--solver', type=str, default='julia', choices=['julia', 'jax'],
                        help="Solver for policy synthesis odIMDP ('julia')"
                             "or JAX robust policy iteration on the joint IMDP ('jax')")
    parser.add_argument('--julia_threads', type=str, default='auto',
                        help="Number of threads to use")
    parser.add_argument('--policy_iteration', action=argparse.BooleanOptionalAction, default=True,
                        help="If true, run policy iteration. Otherwise, run value iteration")
    parser.add_argument('--batch_size', type=_positive_int, default=100,
                        help="Number of state regions to process per batch when computing probabilty intervals.")
    parser.add_argument('--frs_batch_size', type=_positive_int, default=1000,
                        help="Number of state regions to process per batch when computing forward reachable sets.")
    parser.add_argument('--num_samples', type=_positive_int, default=10000,
                        help="Number of samples per state-action pair.")
    parser.add_argument('--frs_num_samples', type=_positive_int, default=500,
                        help="Number of samples per state-action pair when computing forward reachable sets.")
    parser.add_argument('--alpha', type=_probability, default=0,
                        help="Empirical coverage of the FRS")
    parser.add_argument('--pac_beta', type=_probability, default=0.05,
                        help="Confidence level for PAC bounds on the transitions.")
    parser.add_argument('--log-level', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging verbosity level')
    parser.add_argument('--output_root', type=str, default='output',
                        help='Base directory where per-run output folders are created')
    parser.add_argument('--load_checkpoint', type=str, default=None, metavar='PATH',
                        help='Path to a checkpoint.pkl file saved by a previous run. '
                             'When set, the IMDP abstraction generation is skipped and '
                             'model, partition, and IMDP are loaded from the checkpoint.')
    parser.add_argument('--save_checkpoint', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, save checkpoints during execution")

    # Plotting options
    parser.add_argument('--plot_grid', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, plot unit grids in figures")
    parser.add_argument('--plot_title', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, plot titles in figures")
    parser.add_argument('--plot_ticks', action=argparse.BooleanOptionalAction, default=True,
                        help="If True, plot ticks in figures")

    # Parse arguments
    args = parser.parse_args(argv)

    # Canonicalize alias.
    if args.noise_distr == 'normal':
        args.noise_distr = 'gaussian'

    return args
