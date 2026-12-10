import json
import numpy as np

from experiments.exp_ecog_jode.run import dump,jacobian_to_physical,save_history,save_params,zero_j_baseline


def test_atomic_run_artifacts_leave_no_temporary_files(tmp_path):
    metadata=tmp_path/"metadata.json"
    dump(metadata,{"status":"running","epoch":3})
    assert json.loads(metadata.read_text())=={"status":"running","epoch":3}

    params=({"w":np.arange(6).reshape(2,3),"b":np.arange(3)},)
    checkpoint=tmp_path/"last_params.npz"
    save_params(checkpoint,params)
    with np.load(checkpoint) as saved:
        np.testing.assert_array_equal(saved["weight_0"],params[0]["w"])
        np.testing.assert_array_equal(saved["bias_0"],params[0]["b"])

    history=tmp_path/"history.csv"
    save_history(history,[(1,70,0.25,0.2,0.05,0.5,0,1.2)])
    assert history.read_text().splitlines()[1].startswith("1,70,0.25,0.2,0.05,0.5")
    assert not list(tmp_path.glob("*.tmp*"))


def test_zero_j_baseline_uses_constant_anchor_velocity():
    time=np.arange(6,dtype=float); trajectory=np.stack((time,2*time),axis=-1)[None,:,:]
    dataset={"warmup":3,"dt":1.0,"physical_windows":{"val":trajectory,"test":trajectory},"normalization":{"physical_channel_range":np.array([1.0,1.0])}}
    result=zero_j_baseline(dataset,np.array([1.0,1.0]))
    assert result["val_raw_mse"]==0.0 and result["test_raw_mse"]==0.0

def test_jacobian_is_returned_to_physical_coordinates():
    jz=np.array([[1.0,2.0],[3.0,4.0]]); scale=np.array([10.0,2.0])
    expected=np.diag(scale)@jz@np.diag(1/scale)
    np.testing.assert_allclose(jacobian_to_physical(jz,scale),expected)
