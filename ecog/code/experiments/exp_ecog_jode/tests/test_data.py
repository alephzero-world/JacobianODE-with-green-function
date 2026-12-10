from pathlib import Path
import h5py
import numpy as np
from experiments.exp_ecog_jode.data import build_dataset,channel_range,discover,preprocess

CHANNELS=np.array([7,14,19,28,41,44,47,50,69,78,85,92,102,108,110,120])
def write_epoch(path:Path,offset):
    path.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(path,"w") as f:
        f["X_epoch"]=np.arange(16*400,dtype=float).reshape(16,400)+offset
        f["fs"]=np.array([[1000.]])
        f["originalChannels"]=CHANNELS.reshape(1,-1)

def write_ioi_epoch(path:Path,offset,source_rank):
    write_epoch(path,offset)
    with h5py.File(path,"a") as f: f["sourceIOIRank"]=np.array([[source_rank]],dtype=float)

def test_export_contract_and_grouped_windows(tmp_path):
    for stage in ("NREM","REM"):
        for interval in range(1,4):
            for epoch in range(1,3): write_epoch(tmp_path/stage/f"H1_{stage}_interval{interval:02d}_epoch{epoch:02d}.mat",interval*10000+epoch)
    records=discover(tmp_path)
    assert records[0].values.shape==(400,16)
    data=build_dataset(records,{"target_fs":250,"window_samples":50,"window_stride":50,"warmup_samples":30,"split_fractions":[.7,.15,.15],"split_seed":1})
    assert data["windows"]["train"].shape[-2:]==(50,16)
    assert channel_range(data["windows"]["train"]).shape==(16,)
    for record in records: assert data["assignment"][record.group] in {"train","val","test"}

def test_real_interval_counts_follow_five_two_two_ratio(tmp_path):
    for stage,total in (("REM",18),("NREM",8)):
        for interval in range(1,total+1):
            write_epoch(tmp_path/stage/f"H1_{stage}_interval{interval:02d}_epoch01.mat",interval)
    data=build_dataset(discover(tmp_path),{"target_fs":250,"window_samples":50,"window_stride":50,"warmup_samples":30,"split_fractions":[5,2,2],"split_seed":20261128})
    counts={stage:{split:0 for split in ("train","val","test")} for stage in ("REM","NREM")}
    for group,split in data["assignment"].items(): counts[group.split("_")[0]][split]+=1
    assert counts=={"REM":{"train":10,"val":4,"test":4},"NREM":{"train":4,"val":2,"test":2}}

def test_single_interval_uses_chronological_epoch_split(tmp_path):
    for epoch in range(1,6):
        write_epoch(tmp_path/"REM"/f"H1_REM_interval01_epoch{epoch:02d}.mat",epoch)
    data=build_dataset(discover(tmp_path),{"selection":{"stage":"REM","intervals":[1]},"split_unit":"epoch","target_fs":250,"window_samples":50,"window_stride":50,"warmup_samples":30,"split_fractions":[5,2,2],"split_seed":1})
    assert data["assignment"]=={
        "REM_interval01_epoch01":"train","REM_interval01_epoch02":"train","REM_interval01_epoch03":"train",
        "REM_interval01_epoch04":"val","REM_interval01_epoch05":"test",
    }
    assert {item["epoch"] for item in data["metadata"]["train"]}=={1,2,3}
    assert {item["epoch"] for item in data["metadata"]["val"]}=={4}
    assert {item["epoch"] for item in data["metadata"]["test"]}=={5}

def test_single_interval_diagnostic_uses_chronological_window_split(tmp_path):
    write_ioi_epoch(tmp_path/"IOI"/"H1_IOI_interval01_epoch01.mat",0,1)
    data=build_dataset(discover(tmp_path),{"selection":{"stage":"IOI","intervals":[1]},"split_unit":"window","target_fs":250,"window_samples":25,"window_stride":25,"warmup_samples":15,"split_fractions":[5,2,2],"split_seed":1})
    assert data["assignment"]=={0:"train",1:"train",2:"val",3:"test"}
    assert [item["start"] for item in data["metadata"]["train"]]==[0,25]
    assert [item["start"] for item in data["metadata"]["val"]]==[50]
    assert [item["start"] for item in data["metadata"]["test"]]==[75]

def test_normalization_is_fit_on_train_only_and_reversible(tmp_path):
    for epoch,offset in enumerate((0,10_000,20_000,30_000,40_000),1):
        write_epoch(tmp_path/"REM"/f"H1_REM_interval01_epoch{epoch:02d}.mat",offset)
    cfg={"selection":{"stage":"REM","intervals":[1]},"split_unit":"epoch","normalization":{"enabled":True,"center":"mean","scale":"range"},"target_fs":250,"window_samples":50,"window_stride":50,"warmup_samples":30,"split_fractions":[5,2,2],"split_seed":1}
    data=build_dataset(discover(tmp_path),cfg); norm=data["normalization"]
    expected_center=np.mean(data["physical_windows"]["train"],axis=(0,1)); expected_scale=np.ptp(data["physical_windows"]["train"],axis=(0,1))
    np.testing.assert_allclose(norm["center"],expected_center); np.testing.assert_allclose(norm["scale"],expected_scale)
    for split in ("train","val","test"):
        restored=data["windows"][split]*norm["scale"]+norm["center"]
        np.testing.assert_allclose(restored,data["physical_windows"][split])

def test_car_is_applied_within_each_time_sample():
    values=np.arange(80,dtype=float).reshape(10,8)
    transformed=preprocess(values,1000,{"car":True})
    np.testing.assert_allclose(np.mean(transformed,axis=1),0,atol=1e-12)

def test_ioi_siblings_from_one_source_never_cross_splits(tmp_path):
    interval=0
    for source in range(1,7):
        for sibling in range(3):
            interval+=1; write_ioi_epoch(tmp_path/"IOI"/f"H1_IOI_interval{interval:02d}_epoch01.mat",interval,source)
    data=build_dataset(discover(tmp_path),{"selection":{"stage":"IOI"},"split_unit":"interval","target_fs":250,"window_samples":50,"window_stride":50,"warmup_samples":30,"split_fractions":[5,2,2],"split_seed":1})
    assert len(data["assignment"])==6
    for source in range(1,7): assert f"IOI_source{source:02d}" in data["assignment"]
