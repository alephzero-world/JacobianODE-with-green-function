"""Load v7.3 MAT exports and construct interval-grouped ECoG windows."""
from dataclasses import dataclass
from pathlib import Path
import re
import h5py
import numpy as np
from scipy.signal import butter,filtfilt,iirnotch,resample_poly,sosfiltfilt

PATTERN=re.compile(r"^H1_(NREM|REM|IOI)_interval(\d+)_epoch(\d+)\.mat$",re.I)
@dataclass(frozen=True)
class Epoch:
    path:Path; stage:str; interval:int; epoch:int; fs:float; channels:tuple; values:np.ndarray; source_group:int|None=None
    @property
    def group(self): return f"{self.stage}_source{self.source_group:02d}" if self.source_group is not None else f"{self.stage}_interval{self.interval:02d}"
    @property
    def epoch_group(self): return f"{self.stage}_interval{self.interval:02d}_epoch{self.epoch:02d}"

def load_epoch(path):
    path=Path(path); match=PATTERN.match(path.name)
    if not match: raise ValueError(f"Unexpected epoch filename: {path.name}")
    with h5py.File(path,"r") as f:
        missing={"X_epoch","fs","originalChannels"}-set(f.keys())
        if missing: raise ValueError(f"{path} missing {sorted(missing)}")
        raw=np.asarray(f["X_epoch"],dtype=np.float64)
        fs=float(np.asarray(f["fs"]).squeeze())
        channels=tuple(int(x) for x in np.asarray(f["originalChannels"]).ravel())
        source_group=int(np.asarray(f["sourceIOIRank"]).squeeze()) if "sourceIOIRank" in f else None
    if raw.ndim!=2 or len(channels)<2: raise ValueError(f"Invalid epoch: {raw.shape}")
    if raw.shape[0]==len(channels): values=raw.T
    elif raw.shape[1]==len(channels): values=raw
    else: raise ValueError(f"No axis matches {len(channels)} channels: {raw.shape}")
    if fs<=0 or not np.isfinite(values).all(): raise ValueError(f"Invalid values in {path}")
    return Epoch(path,match[1].upper(),int(match[2]),int(match[3]),fs,channels,np.ascontiguousarray(values),source_group)

def discover(root):
    paths=sorted(Path(root).glob("*/H1_*_interval*_epoch*.mat"))
    if not paths: raise FileNotFoundError(f"No H1 epoch files below {Path(root).resolve()}")
    records=[load_epoch(p) for p in paths]
    if len({r.fs for r in records})!=1 or len({r.channels for r in records})!=1:
        raise ValueError("All files must share fs and originalChannels")
    keys=[(r.stage,r.interval,r.epoch) for r in records]
    if len(keys)!=len(set(keys)): raise ValueError("Duplicate epoch identity")
    return records

def grouped_split(records,fractions,seed):
    fractions=np.asarray(fractions,float); fractions/=fractions.sum()
    if fractions.shape!=(3,) or np.any(fractions<=0): raise ValueError("Need 3 positive split fractions")
    rng=np.random.default_rng(seed); result={}
    for stage in sorted({r.stage for r in records}):
        groups=np.array(sorted({r.group for r in records if r.stage==stage}))
        if len(groups)<3: raise ValueError(f"{stage} needs >=3 consensus intervals")
        groups=groups[rng.permutation(len(groups))]
        counts=np.floor(fractions*len(groups)).astype(int); counts[counts==0]=1
        while counts.sum()>len(groups): counts[np.argmax(counts)]-=1
        while counts.sum()<len(groups): counts[np.argmax(fractions*len(groups)-counts)]+=1
        pos=0
        for name,count in zip(("train","val","test"),counts,strict=True):
            for group in groups[pos:pos+count]: result[str(group)]=name
            pos+=count
    return result

def chronological_epoch_split(records,fractions):
    fractions=np.asarray(fractions,float); fractions/=fractions.sum()
    if fractions.shape!=(3,) or np.any(fractions<=0): raise ValueError("Need 3 positive split fractions")
    units=sorted({r.epoch_group for r in records})
    if len(units)<3: raise ValueError("Epoch split needs at least 3 epochs")
    counts=np.floor(fractions*len(units)).astype(int); counts[counts==0]=1
    while counts.sum()>len(units): counts[np.argmax(counts)]-=1
    while counts.sum()<len(units): counts[np.argmax(fractions*len(units)-counts)]+=1
    result={}; pos=0
    for name,count in zip(("train","val","test"),counts,strict=True):
        for unit in units[pos:pos+count]: result[unit]=name
        pos+=count
    return result

def chronological_window_split(number_of_windows,fractions):
    """Split one record's windows for numerical-training diagnostics only."""
    fractions=np.asarray(fractions,float); fractions/=fractions.sum()
    if fractions.shape!=(3,) or np.any(fractions<=0): raise ValueError("Need 3 positive split fractions")
    if number_of_windows<3: raise ValueError("Window split needs at least 3 windows")
    counts=np.floor(fractions*number_of_windows).astype(int); counts[counts==0]=1
    while counts.sum()>number_of_windows: counts[np.argmax(counts)]-=1
    while counts.sum()<number_of_windows: counts[np.argmax(fractions*number_of_windows-counts)]+=1
    result={}; pos=0
    for name,count in zip(("train","val","test"),counts,strict=True):
        for index in range(pos,pos+count): result[index]=name
        pos+=count
    return result

def preprocess(values,fs,cfg):
    """Apply an ablation-safe transform inside one exported epoch only."""
    cfg=cfg or {}; x=np.asarray(values,dtype=np.float64).copy()
    if cfg.get("car",False): x-=np.mean(x,axis=1,keepdims=True)
    notch=cfg.get("notch",{})
    if notch.get("enabled",False):
        quality=float(notch.get("quality_factor",30.0))
        frequencies=notch.get("frequencies_hz",[60.0])
        for frequency in frequencies:
            frequency=float(frequency)
            if not 0<frequency<fs/2: raise ValueError(f"Invalid notch frequency {frequency} for fs={fs}")
            b,a=iirnotch(frequency,quality,fs=fs); x=filtfilt(b,a,x,axis=0)
    bandpass=cfg.get("bandpass",{})
    if bandpass.get("enabled",False):
        low,high=(float(v) for v in bandpass.get("hz",[0.5,45.0])); order=int(bandpass.get("order",4))
        if not 0<low<high<fs/2: raise ValueError(f"Invalid bandpass [{low}, {high}] for fs={fs}")
        x=sosfiltfilt(butter(order,[low,high],btype="bandpass",fs=fs,output="sos"),x,axis=0)
    return np.ascontiguousarray(x)

def build_dataset(records,cfg):
    selection=cfg.get("selection")
    if selection:
        stage=str(selection["stage"]).upper(); intervals=selection.get("intervals")
        intervals=None if intervals is None else {int(x) for x in intervals}
        records=[r for r in records if r.stage==stage and (intervals is None or r.interval in intervals)]
        if not records: raise ValueError(f"No records match selection {selection}")
    target=float(cfg["target_fs"]); length=int(cfg["window_samples"]); stride=int(cfg["window_stride"]); warmup=int(cfg["warmup_samples"])
    if not 1<warmup<length or stride<1: raise ValueError("Invalid window/warmup/stride")
    source=records[0].fs; ratio=source/target; factor=round(ratio)
    if target<=0 or target>source or not np.isclose(ratio,factor): raise ValueError("target_fs must divide source fs")
    split_unit=cfg.get("split_unit","interval")
    if split_unit=="interval": assignment=grouped_split(records,cfg["split_fractions"],int(cfg["split_seed"]))
    elif split_unit=="epoch": assignment=chronological_epoch_split(records,cfg["split_fractions"])
    elif split_unit=="window":
        if len(records)!=1: raise ValueError("Diagnostic window split requires exactly one selected interval")
        number_of_samples=int(round(len(records[0].values)*target/source))
        number_of_windows=len(range(0,number_of_samples-length+1,stride))
        assignment=chronological_window_split(number_of_windows,cfg["split_fractions"])
    else: raise ValueError("split_unit must be interval, epoch, or window")
    values={k:[] for k in ("train","val","test")}; metadata={k:[] for k in values}
    for r in records:
        filtered=preprocess(r.values,r.fs,cfg.get("preprocessing"))
        x=filtered if factor==1 else resample_poly(filtered,1,factor,axis=0)
        for window_index,start in enumerate(range(0,len(x)-length+1,stride)):
            unit=r.group if split_unit=="interval" else (r.epoch_group if split_unit=="epoch" else window_index)
            split=assignment[unit]
            values[split].append(x[start:start+length]); metadata[split].append({"file":str(r.path),"stage":r.stage,"group":r.group,"epoch_group":r.epoch_group,"epoch":r.epoch,"start":start})
    physical={k:np.stack(v).astype(np.float64,copy=False) for k,v in values.items() if v}
    if set(physical)!={"train","val","test"}: raise ValueError("A split produced no windows")
    train=physical["train"]; physical_range=channel_range(train); norm=cfg.get("normalization",{})
    enabled=bool(norm.get("enabled",False)); center_method=norm.get("center","mean"); scale_method=norm.get("scale","range")
    if center_method!="mean" or scale_method!="range": raise ValueError("Only train mean/range normalization is supported")
    center=np.mean(train,axis=(0,1)) if enabled else np.zeros(train.shape[-1]); coordinate_scale=physical_range if enabled else np.ones(train.shape[-1])
    arrays={k:np.ascontiguousarray((v-center)/coordinate_scale) for k,v in physical.items()}
    normalization={"enabled":enabled,"fit_split":"train","center_method":center_method,"scale_method":scale_method,"center":center,"scale":coordinate_scale,"physical_channel_range":physical_range}
    return {"windows":arrays,"physical_windows":physical,"normalization":normalization,"preprocessing":cfg.get("preprocessing",{}),"metadata":metadata,"assignment":assignment,"split_unit":split_unit,"channels":records[0].channels,"source_fs":source,"target_fs":target,"dt":1/target,"warmup":warmup}

def channel_range(train):
    scale=np.ptp(train,axis=(0,1))
    if np.any(scale<=0) or not np.isfinite(scale).all(): raise ValueError("Non-positive training channel range")
    return scale
