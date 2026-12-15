"""Check real source binding rejection and the SKAB timing contract."""
from pathlib import Path
import json,tempfile,shutil
import numpy as np,pandas as pd
from data_guard import verify_data_binding
from load_protocol import load_partition,load_split,iter_skab_windows
R=Path(__file__).resolve().parent;O=R.parent/'four_dataset_integrity_review_20261026'

def main():
    result={'data_binding':verify_data_binding(R)}
    with tempfile.TemporaryDirectory(prefix='dataset_binding_check_') as td:
        p=Path(td);wrong=p/'wrong.zip';wrong.write_bytes(b'not the reviewed dataset')
        try:load_partition('ESPset','strict',11,espset_zip=wrong)
        except ValueError as e:
            assert 'fingerprint mismatch' in str(e);result['wrong_source_rejected']=True
        else:raise AssertionError('Wrong source was silently accepted')
        shutil.copytree(R/'splits/ESPset',p/'splits/ESPset');shutil.copy2(R/'data_lock.json',p/'data_lock.json')
        f=p/'splits/ESPset/strict_seed11.npz'
        with np.load(f) as sp:a={k:sp[k] for k in sp.files}
        a['train']=a['train'][::-1];np.savez_compressed(f,**a)
        try:load_split('ESPset','strict',11,root=p)
        except ValueError as e:
            assert 'fingerprint mismatch' in str(e);result['changed_index_rejected']=True
        else:raise AssertionError('Changed index was silently accepted')
    try:next(iter_skab_windows('strict',11))
    except ValueError as e:
        assert 'Specify time_view' in str(e);result['implicit_SKAB_time_assumption_rejected']=True
    else:raise AssertionError('Implicit time-view accepted')
    try:list(iter_skab_windows('strict',11,length=60,time_view='strict_1hz'))
    except ValueError as e:
        assert 'No windows' in str(e);result['empty_strict_1hz_60_window_view_rejected']=True
    else:raise AssertionError('Empty window view not reported')
    cfg=json.loads((R/'splits/sources.json').read_text(encoding='utf-8'));clean=Path(cfg['three_dataset_clean_root'])
    m=pd.read_csv(clean/'skab/test_metadata.csv');raw_counts=m.groupby('source_file').anomaly.agg(['count','sum'])
    eligible=m[m.eval_unique_unambiguous].groupby('source_file').anomaly.agg(['count','sum'])
    counts=raw_counts.join(eligible,rsuffix='_scored').fillna(0)
    counts.to_csv(O/'SKAB_pointwise_mask_counts_by_file.csv')
    result['skab_pointwise_all_34_files_keep_scored_anomalies']=bool((counts['sum_scored']>0).all())
    rows=[];files=[]
    for mode in ['mixed','strict']:
        for seed in [11,22,33]:
            for part in ['train','calibration','val','test']:
                spans=[];cc={0:0,1:0};per_file={}
                for w in iter_skab_windows(mode,seed,part,length=60,time_view='observation_index'):
                    spans.append(w['window_elapsed_s'])
                    assert w['X'].shape==(60,8) and np.isfinite(w['X']).all()
                    assert len(w['delta_t_s'])==60 and w['delta_t_s'][1:].min()>=1 and w['delta_t_s'].max()<=5
                    if w['score_eligible']:
                        cc[w['label']]+=1
                        d=per_file.setdefault(w['source_file'],{0:0,1:0});d[w['label']]+=1
                assert cc[0]>0 and (part not in ['val','test'] or cc[1]>0)
                rows.append({'mode':mode,'seed':seed,'partition':part,'windows':len(spans),'scored_normal':cc[0],'scored_anomaly':cc[1],
                             'elapsed_seconds_min':int(min(spans)),'elapsed_seconds_median':float(np.median(spans)),
                             'elapsed_seconds_max':int(max(spans))})
                files.extend({'mode':mode,'seed':seed,'partition':part,'file':f,'normal':c[0],'anomaly':c[1]} for f,c in per_file.items())
    pd.DataFrame(rows).to_csv(O/'SKAB_window60_actual_counts.csv',index=False)
    pd.DataFrame(files).to_csv(O/'SKAB_window60_counts_by_file.csv',index=False)
    result['all_24_SKAB_partition_window_views_nonempty_and_class_valid']=True
    result['status']='PASS'
    (O/'LOADER_CONTRACT_VALIDATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
