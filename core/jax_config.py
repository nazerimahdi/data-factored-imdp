import argparse
import logging

import jax
import numpy as np

logger = logging.getLogger(__name__)


def configure_jax(args: argparse.Namespace) -> None:
    jax.config.update("jax_default_matmul_precision", "high")

    # Run all floats in float64. This also makes JAX's default int64 and keeps int64 partition cell
    # keys on fine grids, where int32 keys would wrap and alias distinct cells.
    jax.config.update("jax_enable_x64", True)

    args.floatprecision = np.float64

    if args.gpu:
        jax.config.update('jax_platform_name', 'gpu')
        logger.info('Requested to run on GPU')
    else:
        jax.config.update('jax_platform_name', 'cpu')
        logger.info('Requested to run on CPU')

    if args.gpu_rvi:
        args.rvi_device = jax.devices('gpu')[0]
        logger.info('Requested to run RVI on GPU')
    else:
        args.rvi_device = jax.devices('cpu')[0]
        logger.info('Requested to run RVI on CPU')

    logger.info('JAX backend in use: %s', args.rvi_device.platform)
    logger.debug('JAX devices (%s): %s', args.rvi_device.platform, jax.devices(args.rvi_device.platform))

    logger.info('Float precision: %s | JAX x64: %s',
                np.dtype(args.floatprecision).name,
                'enabled' if jax.config.read('jax_enable_x64') else 'disabled')
