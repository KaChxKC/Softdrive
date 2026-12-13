import numpy as np

import softdrive


def test_package_imports():
    assert softdrive.__version__ == "0.1.0"


def test_numpy_works():
    assert np.allclose(np.linspace(0, 1, 3), [0.0, 0.5, 1.0])
