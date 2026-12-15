"""Verify transformations against author semantics and the real locked cleaned inputs."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from preprocessing import *
from published_peecom_features import published_feature_matrix
R=Path(__file__).resolve().parent

def main():
    api=locked_api();cfg=json.loads((api.ROOT/'splits/sources.json').read_text(encoding='utf-8'));clean=Path(cfg['three_dataset_clean_root'])
    result={};schema=json.loads((clean/'zema/schema.json').read_text(encoding='utf-8'))
    ch={n:np.asarray(np.load(clean/'zema/channels'/f'{n}.npy',mmap_mode='r')[[0,731,732,1464,2204]]) for n in schema['channel_sets']['all17']}
    names=['EPS1','PS1','FS1','TS1'];new=zema_author_1000(ch,names)
    for i,n in enumerate(names):
        frame=pd.DataFrame(ch[n].T,index=pd.timedelta_range('0s','60s',periods=ch[n].shape[1]))
        ref=frame.resample('10ms').ffill().to_numpy().T[:,1:]
        assert ref.shape[1]==6000
        ref=ref.reshape(len(ref),1000,6).mean(axis=-1)
        assert np.array_equal(new[:,:,i],ref),n
    result['zema_resampling_matches_pandas_author_ETL']=True
    feats={}
    for budget in ['physical14','all17']:
        xx,columns,quality=published_feature_matrix({n:ch[n] for n in schema['channel_sets'][budget]})
        assert np.isfinite(xx).all() and len(xx)==5
        j=columns.index('pressure_diff_PS1_PS2');assert np.allclose(xx[:,j],ch['PS1'].mean(1)-ch['PS2'].mean(1))
        j=columns.index('EPS1_rms');assert np.allclose(xx[:,j],np.sqrt((ch['EPS1']**2).mean(1)))
        feats[budget]={'dimensions':xx.shape[1],'columns':columns,'quality_policy':quality}
    result['PEECOM_feature_views']=feats
    # Boundary-specific MA semantics, including the author's exclusion of current value after warm-up.
    a=np.arange(40,dtype=float)[None,:,None];z=author_ma15(a)
    assert z[0,0,0]==0 and z[0,14,0]==7 and z[0,15,0]==7 and z[0,16,0]==8
    result['RAVEN_ma15_author_boundary_semantics']=True
    c=np.load(clean/'cranfield/X_records.npy',mmap_mode='r')[:2,:,2:3].reshape(-1,400,1)
    mm=sample_minmax(author_ma15(c));assert np.isfinite(mm).all() and mm.min()>=-1 and mm.max()<=1
    const=np.ones((3,64,2));assert np.array_equal(sample_minmax(const),np.zeros_like(const))
    assert np.array_equal(sample_zscore(const),np.zeros_like(const))
    result['constant_input_guards']=True
    s=TrainChannelScale('channel_max').fit(new);h=json.dumps(s.state());s.transform(new[:1]*2)
    assert h==json.dumps(s.state())
    try:TrainChannelScale().fit(new,partition='test')
    except ValueError:pass
    else:raise AssertionError('Test fitting accepted')
    result['train_only_scaling_enforced']=True
    xx,mask=moment_left_pad(np.ones((2,64,8)));assert xx.shape==(2,8,512) and (mask.sum(1)==64).all()
    patch=(mask.reshape(2,64,8).sum(-1)==8)
    assert (patch.sum(1)==8).all() and (xx[:,:,:448]==0).all()
    try:moment_left_pad(np.ones((1,60,8)))
    except ValueError:pass
    else:raise AssertionError('Partial64/60 patch view accepted')
    result['MOMENT64_observations_all8_patches_visible_and_padding_masked']=True
    rows=[]
    for mode in ['mixed','strict']:
        for seed in [11,22,33]:
            for part in ['train','calibration','val','test']:
                counts={0:0,1:0};spans=[];total=0
                for w in iter_recipe_windows('ConvAE',mode,seed,part):
                    assert w['model_X'].shape==(64,8);total+=1;spans.append(w['window_elapsed_s'])
                    if w['score_eligible']:counts[w['label']]+=1
                assert counts[0]>0 and (part not in ['val','test'] or counts[1]>0)
                rows.append({'mode':mode,'seed':seed,'partition':part,'windows':total,'normal_scored':counts[0],'anomaly_scored':counts[1],
                   'elapsed_s_min':min(spans),'elapsed_s_max':max(spans)})
    pd.DataFrame(rows).to_csv(R/'SKAB_CONTEXT64_COVERAGE.csv',index=False)
    result['all6_SKAB_protocols_context64_class_coverage']=True
    result['status']='PASS_FOR_INPUT_TRANSFORMS_ONLY'
    result['model_training_or_pretrained_checkpoint_runtime_verified']=False
    (R/'PREPROCESSING_VALIDATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='PEECOM_feature_views'},ensure_ascii=False,indent=2))
    print('Feature dimensions:',{k:v['dimensions'] for k,v in feats.items()})
if __name__=='__main__':main()
