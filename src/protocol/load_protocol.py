"""Read seed11/22/33 protocols without using old seed42/123/2024 split/scaler files."""
from pathlib import Path
import io,json,zipfile
from functools import lru_cache
import numpy as np
from data_guard import verify_protocol,verify_sources
ROOT=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def load_split(dataset,protocol,seed,root=ROOT):
    if dataset not in ['ESPset','ZeMA','Cranfield'] or protocol not in ['mixed','strict'] or seed not in [11,22,33]:
        raise ValueError('Choose a declared dataset, mixed/strict, and seed 11/22/33')
    verify_protocol(root,dataset)
    p=Path(root)/'splits'/dataset;stem=f'{protocol}_seed{seed}'
    with np.load(p/f'{stem}.npz',allow_pickle=False) as z:idx={k:z[k].copy() for k in z.files}
    return {'indices':idx,'metadata':read(p/f'{stem}.json'),'normalizer':read(p/'normalizers'/f'{stem}.json')}

@lru_cache(maxsize=1)
def _esp(path):
    with zipfile.ZipFile(path) as z:
        return (np.load(io.BytesIO(z.read('dataset/spectrum_window_raw_float32.npy')),allow_pickle=False),
           np.load(io.BytesIO(z.read('dataset/features/recomputed_standard_rms_float64.npy')),allow_pickle=False))

def load_partition(dataset,protocol,seed,partition='train',normalize=True,channel_set='physical14',cycles=False,
                   sensor_only=True,root=ROOT,clean_root=None,espset_zip=None):
    root=Path(root);sp=load_split(dataset,protocol,seed,root);ids=sp['indices'][partition];sc=sp['normalizer']
    cfg=read(root/'splits/sources.json');clean=Path(clean_root or cfg['three_dataset_clean_root'])
    verify_sources(root,dataset,clean,espset_zip or cfg['espset_zip'])
    p=root/'splits'/dataset
    if dataset=='ESPset':
        x,e=_esp(str(espset_zip or cfg['espset_zip']));X=np.asarray(x[ids]);expert=e[ids]
        if normalize:
            X=np.log1p(X/sc['spectrum_train_q99_scale']);expert=(expert-np.array(sc['expert']['mean']))/np.array(sc['expert']['std'])
        return {'X':X,'expert':expert,'y':np.load(p/'y.npy')[ids],'indices':ids,
          'device':np.load(p/'device.npy')[ids],'candidate_group':np.load(p/'group.npy')[ids]}
    if dataset=='ZeMA':
        schema=read(clean/'zema/schema.json');X={}
        for name in schema['channel_sets'][channel_set]:
            a=np.load(clean/'zema/channels'/f'{name}.npy',mmap_mode='r',allow_pickle=False)[ids]
            if normalize:a=(a-sc['per_variable'][name]['mean'][0])/sc['per_variable'][name]['std'][0]
            X[name]=a
        raw=np.load(p/'y_original.npy')[ids]
        Y=np.stack([np.searchsorted(schema['original_target_values_by_class_id'][n],raw[:,j]) for j,n in enumerate(sp['metadata']['target_names'])],axis=1)
        return {'X':X,'y':Y,'y_original':raw,'indices':ids,'target_names':sp['metadata']['target_names'],
            'sampling_rates_hz':{n:schema['sampling_rates_hz'][n] for n in X}}
    if dataset=='Cranfield':
        X=np.load(clean/'cranfield/X_records.npy',mmap_mode='r',allow_pickle=False)[ids]
        if normalize:X=(X-np.array(sc['per_channel']['mean']))/np.array(sc['per_channel']['std'])
        if sensor_only:X=X[:,:,1:]
        y=np.load(p/'y.npy')[ids];groups=ids.copy()
        if cycles:X=X.reshape(-1,400,X.shape[-1]);y=np.repeat(y,5);groups=np.repeat(groups,5)
        return {'X':X,'y':y,'parent_record':groups,'indices':ids}
    raise ValueError('Unsupported paper dataset: '+dataset)
