"""The explicit basal boundary survives the real held-context codec."""
import numpy as np
import pytest
from hbuild import expected_of, make
from maple_syrup import floating_held_context as fh


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("mode", ["explicit", "texture_ks"])
def test_shallow_basal_boundary_is_preserved_in_reconstructed_native_context(backend, mode):
    if backend == "numba":
        pytest.importorskip("numba")
    vertical, owner, _ = make(backend=backend, mode=mode, bottom="open_through_base")
    record = fh.export_held_context(vertical)
    metadata, arrays = record.meta(), {k: v.copy() for k, v in record.arrays().items()}
    assert metadata["bottom_drainage"] == "open_through_base"
    parsed = fh.record_from_parts(metadata, arrays)
    rebuilt = fh.reconstruct_held_context(parsed, expected_of(vertical))
    assert rebuilt.config.sha256 == owner.config.sha256
    assert rebuilt.column.sha256 == vertical.held_template().column.sha256
    assert rebuilt.config.bottom_drainage == "open_through_base"
    np.testing.assert_array_equal(rebuilt.column._maps["bottom_open"], owner.column._maps["bottom_open"])
