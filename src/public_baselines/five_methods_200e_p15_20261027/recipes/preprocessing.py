"""Explicit input views; no train/test splitting, sensor imputation, or model training."""
from pathlib import Path
import io, json, zipfile, sys
import numpy as np
import pandas as pd

_HERE=Path(__file__).resolve().parent
DEFAULT_PROTOCOL_ROOT=_HERE.parent/'protocol'

def locked_api(protocol_root=DEFAULT_PROTOCOL_ROOT):
    root=Path(protocol_root).resolve()
    if not (root/'data_lock.json').is_file():raise ValueError('Use the audited v2 protocol directory, including data_lock.json')
    sys.path.insert(0,str(root))
    import load_protocol
    if Path(load_protocol.__file__).resolve().parent!=root:
        raise ValueError('Another load_protocol module is already imported; use a separate process for another protocol root')
    return load_protocol

def sample_zscore(x):
    x=np.asarray(x,dtype=np.float64);std=x.std(axis=1,keepdims=True)
    return (x-x.mean(axis=1,keepdims=True))/np.where(std<1e-12,1.,std)

def author_ma15(x,k=15):
    """RAVEN code: first k points expanding mean; thereafter previous k, excluding current."""
    x=np.asarray(x,dtype=np.float64);out=np.empty_like(x);s=np.concatenate([np.zeros_like(x[:,:1]),x.cumsum(axis=1)],axis=1)
    for t in range(x.shape[1]):
        out[:,t]=(s[:,t+1]/(t+1)) if t<k else ((s[:,t]-s[:,t-k])/k)
    return out

def sample_minmax(x):
    lo=x.min(axis=1,keepdims=True);span=x.max(axis=1,keepdims=True)-lo
    return np.where(span>1e-12,2*(x-lo)/np.where(span>1e-12,span,1.)-1.,0.)

def zema_author_1000(channels,order):
    """Exact author ETL time-grid semantics: endpoints0..60, ffill10ms, dropfirst, mean6.

    This is a model-specific derived view, not a change to the native-rate stored data.
    """
    out=[];nrows=None
    target=np.arange(1,6001,dtype=np.int64)*10_000_000
    for name in order:
        a=np.asarray(channels[name],dtype=np.float64)
        if a.ndim!=2 or a.shape[1] not in [60,600,6000]:raise ValueError(f'Unexpected native length for {name}')
        if nrows is None:nrows=len(a)
        if len(a)!=nrows:raise ValueError('Cycle rows not aligned')
        source=pd.timedelta_range(start='0s',end='60s',periods=a.shape[1]).asi8
        idx=np.searchsorted(source,target,side='right')-1
        out.append(a[:,idx].reshape(len(a),1000,6).mean(axis=-1))
    return np.stack(out,axis=-1)

class TrainChannelScale:
    def __init__(self,kind='standard'):self.kind=kind;self.fitted=False
    def fit(self,x,partition='train'):
        if partition!='train':raise ValueError('Fit only the declared training partition')
        if self.fitted:raise ValueError('Already fitted; do not refit on validation/test')
        a=np.asarray(x,dtype=np.float64);axes=tuple(range(a.ndim-1))
        if self.kind=='standard':self.shift=a.mean(axes);self.scale=a.std(axes)
        elif self.kind=='channel_max':self.shift=np.zeros(a.shape[-1]);self.scale=a.max(axes)
        else:raise ValueError(self.kind)
        self.scale=np.where(np.abs(self.scale)<1e-12,1.,self.scale);self.fitted=True;return self
    def transform(self,x):
        if not self.fitted:raise ValueError('Fit train first')
        return (x-self.shift)/self.scale
    def state(self):return {'kind':self.kind,'fit_partition':'train','shift':self.shift.tolist(),'scale':self.scale.tolist()}


def load_expert_variant(api,variant='recomputed_rss_float64',espset_zip=None):
    cfg=json.loads((api.ROOT/'splits/sources.json').read_text(encoding='utf-8'))
    path=Path(espset_zip or cfg['espset_zip'])
    from data_guard import verify_sources
    verify_sources(api.ROOT,'ESPset',cfg['three_dataset_clean_root'],path)
    allowed=['provided_public_float64','recomputed_rss_float64','recomputed_standard_rms_float64']
    if variant not in allowed:raise ValueError(allowed)
    with zipfile.ZipFile(path) as z:return np.load(io.BytesIO(z.read('dataset/features/'+variant+'.npy')),allow_pickle=False)

def load_recipe_view(dataset,method,mode,seed,partition,protocol_root=DEFAULT_PROTOCOL_ROOT,channel_set='physical14',expert_variant='recomputed_rss_float64',**source_paths):
    """Returns deterministic pre-fit views; learned scaling/feature selection remains TRAIN ONLY.

    Tree features are computed from raw physical units.
    """
    api=locked_api(protocol_root)
    d=api.load_partition(dataset,mode,seed,partition,normalize=False,cycles=(dataset=='Cranfield'),sensor_only=False,channel_set=channel_set,**source_paths)
    d.update(dataset=dataset,method=method,partition=partition,protocol=mode,seed=seed)
    if dataset=='ESPset':
        if method=='RF':
            d['X']=load_expert_variant(api,expert_variant,source_paths.get('espset_zip'))[d['indices']];d['expert_variant']=expert_variant
            d['required_fit_transform']='training-only feature StandardScaler'
        elif method=='InceptionTime':d['X']=sample_zscore(d['X'][:,:,None])
        elif method in ['HydraMR']:
            scale=api.load_split(dataset,mode,seed)['normalizer']['spectrum_train_q99_scale']
            d['X']=np.log1p(d['X']/scale)[:,:,None]
            d['adaptation']='audited train-q99 log1p, not opaque author D.normalize(constant)'
        else:raise ValueError(method)
    elif dataset=='Cranfield':
        # Same current-only budget for all four methods. Five cycles inherit parent record.
        d['X']=author_ma15(d['X'][:,:,2:3]);d['channels']=['current']
        if method=='RAVEN':d['X']=sample_minmax(d['X'])
        elif method=='HydraMR':d['required_fit_transform']='training-only channel StandardScaler; then author feature transforms/scalers'
        elif method not in ['InceptionTime','HydraMR']:raise ValueError(method)
    else:
        if method in ['GCAEC']:
            original_order=['EPS1','PS1','PS2','PS3','PS4','PS5','PS6','FS1','FS2','TS1','TS2','TS3','TS4','VS1','SE','CE','CP']
            order=[n for n in original_order if n in d['X']];d['X']=zema_author_1000(d['X'],order);d['channels']=order
            d['required_fit_transform']='none; internal InstanceNormalization'
        elif method in ['PEECOM','CatBoost']:
            from published_peecom_features import published_feature_matrix
            d['X'],d['feature_names'],d['feature_quality']=published_feature_matrix(d['X'])
            d['required_fit_transform']='train StandardScaler then target-specific SelectKBest50' if method=='PEECOM' else 'none; balanced class weights fit train only'
        else:raise ValueError(method)
    return d

