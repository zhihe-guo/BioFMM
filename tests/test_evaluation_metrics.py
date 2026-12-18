import numpy as np
import pytest

from scripts.evaluate_md22 import error_metrics


def test_force_rmse_pools_components_and_energy_uses_atom_units():
    errors=np.zeros((2,2,3));errors[1]=2
    result=error_metrics([2,-4],errors,atoms=2)
    assert result['energy_mae_meV_atom']==1500
    assert result['energy_rmse_meV_atom']==pytest.approx(np.sqrt(10)*500)
    assert result['force_component_mae_meV_A']==1000
    assert result['force_component_rmse_meV_A']==pytest.approx(np.sqrt(2)*1000)
    with pytest.raises(FloatingPointError):error_metrics([float('nan')],errors,atoms=2)
