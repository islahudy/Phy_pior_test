import numpy as np
import pytest

from physical_prior.physical_reporting import seed_summary


def test_statistics_describe_seeds_not_windows():
    result = seed_summary([1., 2., 3.])
    assert result == {'mean': 2., 'std': 1., 'n_seeds': 3}
    assert seed_summary([2.])['std'] == 0
    with pytest.raises(ValueError):
        seed_summary([np.nan])
