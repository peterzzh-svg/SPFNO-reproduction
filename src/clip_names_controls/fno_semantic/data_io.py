import json,hashlib
import numpy as np
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read_prepared(path,expected_dataset=None,expected_target=None):
    """Prepared arrays must already reflect original train-only transforms and locked splits."""
    path=Path(path)
    with np.load(path,allow_pickle=False) as z:
        d={}
        meta=json.loads(str(z['meta_json'].item()))
        if expected_dataset and meta['dataset']!=expected_dataset:raise ValueError('dataset mismatch')
        if expected_target and meta['target']!=expected_target:raise ValueError('target mismatch')
        for p in ('train','val','test'):
            v={k:np.array(z[f'{p}_{k}']) for k in ('X','y','indices')}
            key=f'{p}_parent_record'
            if key in z:v['parent_record']=np.array(z[key])
            if v['X'].ndim!=3 or v['X'].shape[0]!=len(v['y']):raise ValueError('bad X/y shape')
            if not np.isfinite(v['X']).all() or v['X'].dtype!=np.float32:raise ValueError('nonfinite/nonfloat32 X')
            if v['y'].dtype.kind not in 'iu':raise ValueError('bad labels')
            # Original Cranfield `indices` are PARENT RECORD IDs (1 per 5 cycles),
            # not cycle-level row IDs. ESPset/ZeMA indices are per sample.
            if meta['dataset']!='Cranfield' and len(v['y'])!=len(v['indices']):
                raise ValueError('bad sample indices length')
            v['y']=v['y'].astype(np.int64)
            if len(np.unique(v['indices']))!=len(v['indices']):raise ValueError('repeated split indices')
            d[p]=v
        for a,b in [('train','val'),('train','test'),('val','test')]:
            if np.intersect1d(d[a]['indices'],d[b]['indices']).size:raise ValueError('split overlap')
        # The original task contract is fixed. Reject swapped/mislabeled input files.
        from .texts import class_names
        expected_names=class_names(meta['dataset'],meta['target'])
        expected_shape={'ESPset':(6100,1),'ZeMA':(1000,14),'Cranfield':(400,1)}[meta['dataset']]
        if int(meta['classes'])!=len(expected_names) or meta.get('class_names')!=expected_names:
            raise ValueError('original dataset task class mapping mismatch')
        for part,v in d.items():
            if tuple(v['X'].shape[1:])!=expected_shape:
                raise ValueError(f'{part}: expected input shape [N,{expected_shape[0]},{expected_shape[1]}]')
        nc=int(meta['classes'])
        if sorted(set(d['train']['y'].tolist()))!=list(range(nc)):raise ValueError('train class IDs must be 0..C-1')
        for p in d:
            if np.any(d[p]['y']<0) or np.any(d[p]['y']>=nc):raise ValueError('unknown class in '+p)
        if meta['dataset']=='Cranfield':
            for p,v in d.items():
                if 'parent_record' not in v:raise ValueError('missing parent_record in '+p)
                if len(v['parent_record'])!=len(v['y']):raise ValueError('parent length')
                nparents=len(np.unique(v['parent_record']))
                if len(v['indices'])!=nparents:
                    raise ValueError('Cranfield indices must list parent records, not cycles')
                if set(map(str,v['indices']))!=set(map(str,np.unique(v['parent_record']))):
                    raise ValueError('Cranfield parent index mismatch')
                for q in np.unique(v['parent_record']):
                    if len(np.unique(v['y'][v['parent_record']==q]))!=1:raise ValueError('parent label inconsistent')
                if not all(np.sum(v['parent_record']==q)==5 for q in np.unique(v['parent_record'])):
                    raise ValueError('Cranfield requires exactly five cycles per parent')
            sets=[set(map(str,d[p]['parent_record'])) for p in d]
            if any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))):raise ValueError('parent split leakage')
        return d,meta

def save_prepared(path,d,meta):
    kw={'meta_json':np.array(json.dumps(meta,ensure_ascii=False,sort_keys=True))}
    for p in ('train','val','test'):
        for k in ('X','y','indices','parent_record'):
            if k in d[p]:kw[f'{p}_{k}']=d[p][k]
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**kw)
