import pytest
from scripts.stage4_gpu_worker import _validate_force_checkpoint
def test_known_unsafe_whole_force_checkpoint_is_rejected():
    with pytest.raises(ValueError,match='force-output'):_validate_force_checkpoint({'stream':True,'outer_force_checkpoint':True},True)
    _validate_force_checkpoint({'stream':True,'outer_force_checkpoint':False},True)
