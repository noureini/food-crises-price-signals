import os
import random
import numpy as np
import tensorflow as tf


def setup_seed(seed: int = 42):
    """Set all random seeds + TF op determinism for bit-identical
    runs on the same hardware + same TF/numpy/Python versions.

    Note.  The env vars below (PYTHONHASHSEED, TF_DETERMINISTIC_OPS,
    TF_CUDNN_DETERMINISTIC) are set here for defence-in-depth but
    TensorFlow reads them at *import time*; they are therefore ALSO
    set by ``reproduce.py`` in the environment of every step it
    launches, which is where they actually take effect.  Same for the BLAS thread-
    pool env vars.
    """
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    # Force TF's own intra/inter-op thread pools to single-thread so
    # CPU reductions are bit-identical across runs.  Must be set
    # BEFORE the first TF op executes; if it's too late, TF raises.
    try:
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
    except RuntimeError:
        # Already initialised -- nothing to do.
        pass
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass  # Not available in all TF versions or if already set
