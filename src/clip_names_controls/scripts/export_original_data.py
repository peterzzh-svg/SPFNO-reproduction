"""Faithful exporter of the locked original FNO data protocol.
No dataset bytes are bundled. Run ONLY on server holding the original baseline
`protocol/`, `clean/`, `recipes/`, `review/` and ESPset reviewed zip.
"""
import os,sys,argparse,json,hashlib
from pathlib import Path
import numpy as np
from fno_semantic.data_io import save_prepared,read_prepared

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--baseline-root',default='/SPFNO_ASSETS/five_methods_200e_p15_20261027')
    p.add_argument('--esp-zip',default='/SPFNO_ASSETS/espset_reviewed_v2_20261026/ESPset_reviewed_v2_DATA_CODE_20261026.zip')
    p.add_argument('--dataset',required=True,choices=['ESPset','ZeMA','Cranfield'])
    p.add_argument('--target',required=True)
    p.add_argument('--protocol',required=True,choices=['mixed','strict'])
    p.add_argument('--seed',required=True,type=int,choices=[11,22,33])
    p.add_argument('--out',required=True)
    a=p.parse_args()
    baseline=Path(a.baseline_root).resolve()
    for required in ('protocol','recipes','review','clean'):
        if not (baseline/required).exists():raise FileNotFoundError(str(baseline/required))
    os.environ['BASELINE_ROOT']=str(baseline)
    sys.path[:0]=[str(baseline/'recipes'),str(baseline/'review'),str(baseline)]
    from preprocessing import locked_api,zema_author_1000,author_ma15,TrainChannelScale
    from fno_semantic.texts import class_names
    names=class_names(a.dataset,a.target)
    target_indices={'cooler':0,'valve':1,'pump':2,'accumulator':3}
    if a.dataset=='ZeMA' and a.target not in target_indices:raise ValueError(a.target)
    sources={'clean_root':str(baseline/'clean'),'espset_zip':a.esp_zip}
    api=locked_api(baseline/'protocol')
    split=api.load_split(a.dataset,a.protocol,a.seed)
    d={part:api.load_partition(a.dataset,a.protocol,a.seed,part,normalize=False,
            cycles=(a.dataset=='Cranfield'),sensor_only=False,channel_set='physical14',**sources)
            for part in ('train','val','test')}
    for part,v in d.items():
        if not np.array_equal(v['indices'],split['indices'][part]):raise RuntimeError('protocol partition mismatch')
        if a.dataset=='ESPset':
            v['X']=np.log1p(v['X']/split['normalizer']['spectrum_train_q99_scale'])[:,:,None]
        elif a.dataset=='ZeMA':
            ordered=[x for x in ['EPS1','PS1','PS2','PS3','PS4','PS5','PS6','FS1','FS2','TS1','TS2','TS3','TS4','VS1'] if x in v['X']]
            if len(ordered)!=14:raise RuntimeError('expected 14 ZeMA sensors')
            v['X']=zema_author_1000(v['X'],ordered)
            v['y']=v['y'][:,target_indices[a.target]]
        else:
            v['X']=author_ma15(v['X'][:,:,2:3])
        v['y']=np.asarray(v['y'],dtype=np.int64)
        if sorted(np.unique(v['y']).tolist())!=list(range(len(names))):
            raise RuntimeError(f'{part}: labels not complete/contiguous (original contract violated)')
    if a.dataset=='ZeMA':
        # Verify exact encoded-class -> original physical-state mapping, not by guessing.
        raw_file=baseline/'protocol'/'splits'/'ZeMA'/'y_original.npy'
        if not raw_file.exists():raise FileNotFoundError('ZeMA original-state labels required: '+str(raw_file))
        original_states=np.load(raw_file,allow_pickle=False)
        expected={'cooler':[3,20,100],'valve':[73,80,90,100],
                  'pump':[0,1,2],'accumulator':[90,100,115,130]}[a.target]
        pos=target_indices[a.target]
        seen={}
        for part,v in d.items():
            ix=np.asarray(v['indices'])
            if ix.dtype.kind not in 'iu' or np.any(ix<0) or np.any(ix>=len(original_states)):
                raise ValueError('Cannot verify ZeMA class/state mapping from original row indices')
            actual=original_states[ix,pos]
            for ci in range(len(expected)):
                levels=np.unique(actual[v['y']==ci])
                if len(levels)!=1 or levels[0]!=expected[ci]:
                    raise ValueError(f'ZeMA {a.target} class {ci}: expected original level {expected[ci]}, actual {levels}')
                seen[int(ci)]=int(levels[0])
        print('Verified ZeMA code mapping:',seen)
    if a.dataset=='Cranfield':
        src=baseline/'protocol'/'splits'/'Cranfield'/'class_names.json'
        if not src.exists() or json.loads(src.read_text(encoding='utf-8'))!=names:
            raise ValueError('Cranfield original class order is missing/different')
    if a.dataset!='ESPset':
        scale=TrainChannelScale('standard').fit(d['train']['X'],partition='train')
        for v in d.values():v['X']=scale.transform(v['X'])
        normalizer=scale.state()
    else:normalizer={'kind':'train_q99_log1p','scale':split['normalizer']['spectrum_train_q99_scale']}
    manifest={}
    for part,v in d.items():
        for fld in ('indices','parent_record'):
            if fld in v and np.asarray(v[fld]).dtype.kind=='O':
                v[fld]=np.asarray(v[fld]).astype(str)
        v['X']=np.ascontiguousarray(v['X'],dtype=np.float32)
        if not np.isfinite(v['X']).all():raise RuntimeError('nonfinite')
        manifest[part]={'indices_sha256':hashlib.sha256(v['indices'].tobytes()).hexdigest(),
            'shape':list(v['X'].shape),'counts':np.bincount(v['y'],minlength=len(names)).tolist()}
    meta={'dataset':a.dataset,'target':a.target,'protocol':a.protocol,'seed':a.seed,
          'classes':len(names),'class_names':names,
          'coordinate_input':'torch.linspace(-1,1,L) (original FNO; NOT physical coordinate)',
          'normalizer':normalizer,'partition_manifest':manifest,
          'source_protocol_root':str(baseline/'protocol'),
          'exporter':'faithful port of code/fno/data_view.py original 2026-10-27'}
    save_prepared(a.out,d,meta)
    read_prepared(a.out,a.dataset,a.target)
    print('EXPORTED',a.out,manifest)
if __name__=='__main__':main()
