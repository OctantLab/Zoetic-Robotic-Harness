import numpy as np
from zoetic.common_adapter import inputs


def test_signed_direct_impulses_and_missing_steps_are_recoverable():
    cols = ["action_phase", "step_idx", "direct_buffer_available"]
    rows = np.array([[1, 10, 1], [1, 11, 0], [1, 12, 1], [1, 13, 1]])
    actors = {"coin0": "/coin", "piggy_bank": "/bank"}
    arms = {"left": "/left", "right": "/right"}
    def direct(step, headers):
        return {"channel":"direct","source_step":step,"read_step":step,"available":True,"action_phase":1,"headers":headers}
    def contact(a,b,impulse):
        return {"paths":{"actor0":a,"actor1":b},"contacts":[{"impulse":impulse}]}
    rows_raw = [
        direct(10,[contact("/bank/shell","/coin",[3,0,-4]),contact("/coin","/left/gripper_left",[0,0,-2])]),
        {"channel":"callback","read_step":11,"source_step":None,"headers":[contact("/coin","/bank",[0,0,4])]},
        direct(12,[]), direct(13,[]), direct(13,[]),
    ]
    data=inputs("deposit_coin", rows, cols, rows_raw, actors, arms)
    assert data["available"].tolist()==[True,False,True,False]
    np.testing.assert_equal(data["loads"]["coin0"]["piggy_bank"],[[4,5],[np.nan,np.nan],[0,0],[np.nan,np.nan]])
    np.testing.assert_equal(data["loads"]["coin0"]["left_finger"][0],[-2,2])
    assert np.isnan(data["poses"]["coin0"]).all()
