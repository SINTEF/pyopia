import numpy as np
import pytest

from pyopia import statistics as st


def test_legacy_number_concentration_inverse_round_trip():
    d, _ = st.get_size_bins()
    n = np.arange(1., len(d)+1)
    v = st.vd_from_nd(n, d)
    assert st.vd_to_nd(v, d) == pytest.approx(n)
    assert st.vd_to_nc(v, d) == pytest.approx(n.sum())
