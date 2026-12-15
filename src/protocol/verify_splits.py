from pathlib import Path
import hashlib,io,json,zipfile
import numpy as np
import pandas as pd
from load_protocol import load_split,load_partition,iter_skab_windows
R=Path(__file__).resolve().parent;S=R/'splits'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    catalog=read(S/'catalog.json');assert len(catalog)==24
    assert {x['seed'] for x in catalog}=={11,22,33}
    src=read(S/'sources.json');clean=Path(src['three_dataset_clean_root']);results=[]
    with zipfile.ZipFile(src['espset_zip']) as z:
        old=np.load(io.BytesIO(z.read('dataset/splits/cross_device_grouped.npz')))
        fixed_test=np.sort(old['test'])
    expected={'ESPset':5963,'ZeMA':2205,'Cranfield':777,'SKAB':46234}
    for c in catalog:
        ds=c['dataset'];mode=c['protocol'];seed=c['seed'];p=S/ds
        sp=load_split(ds,mode,seed);parts=sp['indices'];sc=sp['normalizer']
        union=np.concatenate(list(parts.values()));assert len(union)==len(np.unique(union))==expected[ds]
        assert np.array_equal(np.sort(union),np.arange(expected[ds]))
        assert sc['fit_partition']=='train' and sc['train_indices_sha256']==hashlib.sha256(parts['train'].tobytes()).hexdigest()
        for k,v in parts.items():assert fingerprint(v)==c['index_arrays_sha256'][k]
        yy=np.load(p/('y_original.npy' if ds=='ZeMA' else 'y.npy'),allow_pickle=False)
        y=yy if yy.ndim==2 else yy[:,None]
        mask=np.load(p/'evaluation_mask.npy') if ds=='SKAB' else np.ones(len(y),bool)
        for k in ['train','val','test']:
            ids=parts[k]
            if ds=='SKAB' and k=='train':assert set(y[ids,0])=={0};continue
            eligible=ids[mask[ids]]
            for j in range(y.shape[1]):assert set(y[eligible,j])==set(y[:,j])
        if ds=='ESPset':
            g=np.load(p/'group.npy');dev=np.load(p/'device.npy')
            check_groups(g,parts)
            if mode=='strict':
                assert np.array_equal(parts['test'],fixed_test)
                assert set(dev[parts['test']])=={1,9}
                assert not(set(dev[parts['test']])&set(dev[np.r_[parts['train'],parts['val']]]))
        elif ds=='ZeMA':
            if mode=='strict':check_groups(np.load(p/'condition_combination_group.npy'),parts)
            stable=pd.read_csv(p/'cycles.csv').stable.to_numpy()
            for k in ['train','val','test']:
                a=parts[k][stable[parts[k]]]
                for j in range(4):assert set(y[a,j])==set(y[:,j])
        elif ds=='Cranfield':
            rec=pd.read_csv(p/'records.csv');assert rec.sensor_hash.is_unique
            if mode=='strict':
                assert set(rec.loc[parts['test'],'load_kgf'])=={40}
                assert set(rec.loc[np.r_[parts['train'],parts['val']],'load_kgf'])=={-40,20}
            # Exact parent/cycle isolation rather than treating 3885 cycles as independent trials.
            expanded=[np.concatenate([np.arange(i*5,i*5+5) for i in parts[k]]) for k in ['train','val','test']]
            assert not(set(expanded[0])&set(expanded[1]) or set(expanded[0])&set(expanded[2]) or set(expanded[1])&set(expanded[2]))
        else:
            m=pd.read_csv(p/'rows.csv',low_memory=False);obs=[set(m.loc[parts[k],'observation_id']) for k in ['train','val','test','calibration']]
            assert all(not(obs[i]&obs[j]) for i in range(len(obs)) for j in range(i+1,len(obs)))
            assert set(y[parts['calibration'],0])=={0}
            assert m.loc[parts['calibration'],'timestamp_unix_s'].min()-m.loc[parts['train'],'timestamp_unix_s'].max()>60
            if mode=='strict':
                assert not(set(m.loc[parts['val'],'source_file'])&set(m.loc[parts['test'],'source_file']))
                assert not(set(m.loc[parts['val'],'strict_eval_group'])&set(m.loc[parts['test'],'strict_eval_group']))
            else:assert not(set(m.loc[parts['val'],'mixed_eval_group'])&set(m.loc[parts['test'],'mixed_eval_group']))
            for k in ['val','test']:
                assert set(m.loc[parts[k],'family'])=={'other','valve1','valve2'}
                scored=m.loc[parts[k][mask[parts[k]]]]
                assert scored.observation_id.is_unique and not scored.label_conflict.eq(True).any()
                # A meaningful 60-observation causal-window check, not only raw row class counts.
                counts={0:0,1:0}
                for w in iter_skab_windows(mode,seed,k,length=60,stride=1,max_delta_seconds=5,time_view='observation_index'):
                    if w['score_eligible']:counts[w['label']]+=1
                assert all(v>0 for v in counts.values()),(seed,mode,k,counts)
                c.setdefault('causal_window_60_scored_counts',{})[k]=counts
        results.append({'dataset':ds,'protocol':mode,'seed':seed,'passed':True,
                        'causal_window_60_scored_counts':c.get('causal_window_60_scored_counts')})
        print(ds,mode,seed,'PASS',flush=True)
    # Verify scaler numeric values from independent source arrays.
    epath=Path(src['espset_zip'])
    with zipfile.ZipFile(epath) as z:
        ex=np.load(io.BytesIO(z.read('dataset/spectrum_window_raw_float32.npy')))
        ef=np.load(io.BytesIO(z.read('dataset/features/recomputed_standard_rms_float64.npy')))
    for c in catalog:
        sp=load_split(c['dataset'],c['protocol'],c['seed']);idx=sp['indices']['train'];sc=sp['normalizer']
        if c['dataset']=='ESPset':
            assert np.isclose(np.quantile(ex[idx,::16],.99),sc['spectrum_train_q99_scale'])
            assert np.allclose(ef[idx].mean(0),sc['expert']['mean']) and np.allclose(ef[idx].std(0),sc['expert']['std'])
        elif c['dataset']=='Cranfield':
            x=np.load(clean/'cranfield/X_records.npy',mmap_mode='r')[idx]
            assert np.allclose(x.mean((0,1)),sc['per_channel']['mean']) and np.allclose(x.std((0,1)),sc['per_channel']['std'])
        elif c['dataset']=='SKAB':
            x=np.load(clean/'skab/normal_X.npy')[idx]
            assert np.allclose(x.mean(0),sc['per_channel']['mean']) and np.allclose(x.std(0),sc['per_channel']['std'])
        else:
            for name,ss in sc['per_variable'].items():
                x=np.load(clean/'zema/channels'/f'{name}.npy',mmap_mode='r')[idx]
                assert np.isclose(x.mean(),ss['mean'][0]) and np.isclose(x.std(),ss['std'][0])
    # Minimal actual-loader interface checks for all task types.
    for ds in expected:
        for mode in ['mixed','strict']:
            v=load_partition(ds,mode,11,'val',cycles=(ds=='Cranfield'))
            assert len(v['y'])>0
            arrays=list(v['X'].values()) if isinstance(v['X'],dict) else [v['X']]
            assert all(np.isfinite(a).all() for a in arrays)
    dump={'status':'PASS','protocol_files':len(results),'seeds':[11,22,33],
          'full_class_coverage_all_classification_partitions':True,'skab_normal_only_training_exception':True,
          'all_24_training_normalizers_recomputed':True,'results':results}
    (S/'VALIDATION.json').write_text(json.dumps(dump,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ALL24 VERIFIED',flush=True)

def fingerprint(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def check_groups(g,p):
    ss=[set(g[p[k]]) for k in ['train','val','test']]
    assert not(ss[0]&ss[1] or ss[0]&ss[2] or ss[1]&ss[2])
if __name__=='__main__':main()
