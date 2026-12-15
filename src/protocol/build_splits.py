"""Fixed protocols, seeds 11/22/33, full class coverage, no model-score selection."""
from pathlib import Path
import argparse,hashlib,io,json,zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SEEDS=[11,22,33]
N_CANDIDATES=2000

def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def fingerprint(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def full_coverage(y,parts,scored=None):
    y=np.asarray(y);y=y[:,None] if y.ndim==1 else y
    for ids in parts:
        ids=np.asarray(ids,int)
        if scored is not None:ids=ids[scored[ids]]
        if len(ids)==0:return False
        if any(set(y[ids,j])!=set(y[:,j]) for j in range(y.shape[1])):return False
    return True

def partition_score(y,parts,fractions):
    y=np.asarray(y);y=y[:,None] if y.ndim==1 else y
    score=0.
    for ids,frac in zip(parts,fractions):
        score+=5*(len(ids)/len(y)-frac)**2
        for j in range(y.shape[1]):
            for c in np.unique(y[:,j]):
                n=(y[:,j]==c).sum();k=(y[ids,j]==c).sum()
                score+=(k/n-frac)**2/y.shape[1]
    return float(score)

def choose_groups(y,groups,fractions,seed,scored=None):
    """Candidates use independent groups; retain full coverage; optimize counts only."""
    y=np.asarray(y);groups=np.asarray(groups);u,inv=np.unique(groups,return_inverse=True)
    assert abs(sum(fractions)-1)<1e-9
    rng=np.random.default_rng(seed);sizes=[int(round(len(u)*f)) for f in fractions[:-1]]
    assert all(n>0 for n in sizes) and sum(sizes)<len(u)
    best=None;valid=0
    for _ in range(N_CANDIDATES):
        perm=rng.permutation(len(u));cuts=np.cumsum([0,*sizes,len(u)-sum(sizes)])
        assignment=np.empty(len(u),dtype=np.int8)
        for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):assignment[perm[a:b]]=j
        parts=[np.flatnonzero(assignment[inv]==j) for j in range(len(fractions))]
        if not full_coverage(y,parts,scored):continue
        valid+=1;s=partition_score(y,parts,fractions)
        if best is None or s<best[0]:best=s,parts
    if best is None:raise ValueError(f'No full-class group split found, seed={seed}, groups={len(u)}')
    return best[1],{'candidates':N_CANDIDATES,'valid_candidates':valid,'selected_count_balance_score':best[0],
                    'selection_uses':'labels, group IDs and counts only; no sensor features or model results'}

def coverage(y,parts,target_names,scored=None):
    y=np.asarray(y);y=y[:,None] if y.ndim==1 else y
    result={}
    for part,ids in parts.items():
        ids=np.asarray(ids,int);idx=ids if scored is None or part not in ['val','test'] else ids[scored[ids]]
        result[part]={'rows':len(ids),'scored_rows':len(idx),'class_counts':{
            n:{str(int(c)):int((y[idx,j]==c).sum()) for c in np.unique(y[:,j])} for j,n in enumerate(target_names)}}
    return result

def emit(out,dataset,protocol,seed,parts,y,target_names,meta,groups=None,scored=None):
    p=out/dataset;p.mkdir(exist_ok=True)
    parts={k:np.sort(np.asarray(v,dtype=np.int64)) for k,v in parts.items()}
    all_idx=np.concatenate(list(parts.values()))
    assert len(np.unique(all_idx))==len(all_idx)==len(y)
    assert np.array_equal(np.sort(all_idx),np.arange(len(y)))
    if dataset!='SKAB':assert full_coverage(y,[parts[k] for k in ['train','val','test']])
    else:
        assert np.all(np.asarray(y)[parts['train']]==0)
        assert full_coverage(y,[parts['val'],parts['test']],scored)
    if groups is not None:
        gs=[set(np.asarray(groups)[parts[k]]) for k in ['train','val','test']]
        assert not(gs[0]&gs[1] or gs[0]&gs[2] or gs[1]&gs[2])
    stem=f'{protocol}_seed{seed}'
    np.savez_compressed(p/f'{stem}.npz',**parts)
    obj={'dataset':dataset,'protocol':protocol,'seed':seed,'index_unit':meta.pop('index_unit'),
         'index_file':f'{dataset}/{stem}.npz','index_arrays_sha256':{k:fingerprint(v) for k,v in parts.items()},
         'target_names':target_names,'coverage':coverage(y,parts,target_names,scored),**meta}
    dump(p/f'{stem}.json',obj)
    return obj

def espset(src,out):
    z=zipfile.ZipFile(src);d=out/'ESPset';d.mkdir(exist_ok=True)
    arrays={n:np.load(io.BytesIO(z.read('dataset/'+f)),allow_pickle=False) for n,f in
            [('y','labels.npy'),('device','esp_ids.npy'),('group','candidate_group_ids.npy'),('original_id','original_ids.npy')]}
    y=arrays['y'];dev=arrays['device'];g=arrays['group'];n=len(y)
    for k,a in arrays.items():np.save(d/f'{k}.npy',a,allow_pickle=False)
    old=np.load(io.BytesIO(z.read('dataset/splits/cross_device_grouped.npz')),allow_pickle=False)
    test=np.sort(old['test']);assert np.array_equal(test,np.flatnonzero(np.isin(dev,[1,9])))
    pool=np.setdiff1d(np.arange(n),test);rows=[]
    names=['Normal','Unbalance','Faulty sensor','Rubbing','Misalignment']
    dump(d/'label_names.json',names)
    for seed in SEEDS:
        parts,search=choose_groups(y,g,[.7,.1,.2],seed)
        rows.append(emit(out,'ESPset','mixed',seed,dict(zip(['train','val','test'],parts)),y,['fault'],
           {'index_unit':'reviewed_v2_clean_row','group_unit':'near_duplicate_candidate_group','target_ratio':[.7,.1,.2],
            'device_policy':'equipment may appear in multiple partitions; candidate groups stay together','search':search},g))
        vf=.1*n/len(pool);source,search=choose_groups(y[pool],g[pool],[1-vf,vf],seed)
        parts={'train':pool[source[0]],'val':pool[source[1]],'test':test}
        assert not(set(dev[test])&set(dev[np.r_[parts['train'],parts['val']]]))
        rows.append(emit(out,'ESPset','strict',seed,parts,y,['fault'],
           {'index_unit':'reviewed_v2_clean_row','strict_type':'heldout_device_test_with_source_group_validation',
            'test_devices':[1,9],'fixed_test':'exact reviewed-v2 cross_device_grouped test rows and original IDs',
            'validation_policy':'source devices can appear in train and val; near-duplicate candidate groups cannot',
            'three_way_device_disjoint':False,'search':search},g))
    support={names[int(c)]:np.unique(dev[y==c]).tolist() for c in np.unique(y)}
    return rows,{'real_device_id_available':True,'class_device_support':support,
       'three_way_device_disjoint_full_five_classes':False,'reason':'Misalignment occurs only on devices 4 and 9',
       'selected_strict_policy':'reuse previous target devices 1 and 9; all five classes in every partition',
       'input_zip_sha256':hashlib.sha256(src.read_bytes()).hexdigest()}

def zema(src,out):
    p=src/'zema';d=out/'ZeMA';d.mkdir(exist_ok=True)
    y=np.load(p/'y_original.npy',allow_pickle=False);n=len(y)
    _,joint=np.unique(y,axis=0,return_inverse=True)
    np.save(d/'y_original.npy',y,allow_pickle=False);np.save(d/'condition_combination_group.npy',joint,allow_pickle=False)
    meta=pd.read_csv(p/'cycles.csv');meta.to_csv(d/'cycles.csv',index=False)
    rows=[];names=['cooler','valve','pump_leakage','accumulator']
    for seed in SEEDS:
        # Mixed means original complete cycles shuffled; never split windows of one cycle.
        for mode,g in [('mixed',np.arange(n)),('strict',joint)]:
            parts,search=choose_groups(y,g,[.7,.1,.2],seed)
            pp=dict(zip(['train','val','test'],parts))
            # All-classes also survive predeclared stable-only analysis.
            for ids in parts:
                stable_ids=ids[meta.stable.to_numpy()[ids]]
                assert full_coverage(y,[stable_ids])
            rows.append(emit(out,'ZeMA',mode,seed,pp,y,names,
              {'index_unit':'cycle','strict_type':'unseen_joint_condition_combinations' if mode=='strict' else None,
               'group_unit':'four_component_condition_tuple' if mode=='strict' else 'whole_60_second_cycle',
               'real_cross_device':False,'target_ratio':[.7,.1,.2],'search':search,
               'interpretation':'strict generalizes to unseen combinations of known component levels; not unseen cooler classes or devices',
               'stable_only_all_class_coverage_verified':True},g))
    return rows,{'real_device_id_available':False,'condition_combinations':int(len(np.unique(joint))),
       'selected_strict_policy':'four-component tuple disjoint across all three partitions; marginal target classes complete',
       'rejected_protocol':'holding out one cooler class while evaluating all four targets as closed-set',
       'reason':'heldout cooler class would not appear in training',
       'target_definition':'four separate classification heads, not a single 144-class combination classifier'}

def cranfield(src,out):
    p=src/'cranfield';d=out/'Cranfield';d.mkdir(exist_ok=True)
    y=np.load(p/'y.npy',allow_pickle=False);meta=pd.read_csv(p/'records.csv');n=len(y)
    np.save(d/'y.npy',y,allow_pickle=False);meta.to_csv(d/'records.csv',index=False)
    schema=json.loads((p/'schema.json').read_text(encoding='utf-8'));dump(d/'class_names.json',schema['class_names'])
    g=np.arange(n);test=np.flatnonzero(meta.load_kgf.to_numpy()==40);pool=np.setdiff1d(g,test);rows=[]
    for seed in SEEDS:
        parts,search=choose_groups(y,g,[.7,.1,.2],seed)
        rows.append(emit(out,'Cranfield','mixed',seed,dict(zip(['train','val','test'],parts)),y,['state'],
          {'index_unit':'80_second_record','group_unit':'deduplicated_parent_record','target_ratio':[.7,.1,.2],
           'cycles_policy':'all five 400-sample cycles inherit their parent record partition','search':search},g))
        vf=.1*n/len(pool);source,search=choose_groups(y[pool],g[pool],[1-vf,vf],seed)
        parts={'train':pool[source[0]],'val':pool[source[1]],'test':test}
        rows.append(emit(out,'Cranfield','strict',seed,parts,y,['state'],
          {'index_unit':'80_second_record','strict_type':'heldout_load_test','real_cross_device':False,
           'source_loads_kgf':[-40,20],'test_load_kgf':40,'test_fixed_across_seeds':True,
           'validation_policy':'source loads, whole records isolated','cycles_policy':'all five cycles inherit parent record',
           'search':search},g))
    return rows,{'real_device_id_available':False,'loads_kgf':[-40,20,40],
       'selected_strict_policy':'40kgf fixed heldout; -40 and 20kgf source grouped validation',
       'all_13_states_present_on_every_load':True,'independent_sample_unit':'80-second recording, not its five cycles'}

class DSU:
    def __init__(self,n):self.p=list(range(n))
    def find(self,a):
        while self.p[a]!=a:self.p[a]=self.p[self.p[a]];a=self.p[a]
        return a
    def union(self,a,b):self.p[self.find(b)]=self.find(a)

def skab(src,out):
    p=src/'skab';d=out/'SKAB';d.mkdir(exist_ok=True)
    normal=pd.read_csv(p/'normal_clean.csv');test=pd.read_csv(p/'test_metadata.csv')
    normal['source_kind']='clean_normal';test['source_kind']='test_experiment'
    full=pd.concat([normal,test],ignore_index=True);y=full.anomaly.to_numpy(np.int64);n0=len(normal);n=len(full)
    full['global_index']=np.arange(n)
    full['family']=full.source_file.str.split('/').str[0]
    # Metadata CSV has explicit booleans and no duplicated sensor arrays.
    for k,default in [('label_conflict',False),('matches_original_normal_file',False),('eval_official',True),('eval_unique_unambiguous',True)]:
        full[k]=[default if pd.isna(x) else bool(x) for x in full[k]]
    full['partition']=full['partition'].fillna('experiment_context')
    sensors=json.loads((p/'schema.json').read_text(encoding='utf-8'))['sensors']
    full=full.drop(columns=sensors,errors='ignore')
    # Globally valid strict pointwise evaluation: originals retained for context.
    score=np.r_[np.ones(n0,bool),test.eval_unique_unambiguous.to_numpy(bool)]
    np.save(d/'y.npy',y,allow_pickle=False);np.save(d/'evaluation_mask.npy',score,allow_pickle=False)
    normal_split=json.loads((p/'normal_split.json').read_text(encoding='utf-8'))
    train=np.array(normal_split['train'],int);cal=np.array(normal_split['calibration'],int);embargo=np.array(normal_split['embargo'],int)
    pool=np.arange(n0,n);assert not(set(full.loc[np.r_[train,cal],'observation_id'])&set(full.loc[pool,'observation_id']))
    obs=test.observation_id.to_numpy();obs_seen={}
    # Mixed atomic units are non-overlapping 300-second blocks inside long-gap segments.
    block_keys=[]
    for _,part in test.groupby(['source_file','segment_id'],sort=False):
        t=part.timestamp_unix_s.to_numpy();blocks=(t-t[0])//300
        block_keys.extend((int(i),f'{part.source_file.iloc[0]}::{int(part.segment_id.iloc[0])}::{int(b)}') for i,b in zip(part.index,blocks))
    block_keys=dict(block_keys);_,block_ids=np.unique([block_keys[i] for i in range(len(test))],return_inverse=True)
    dsu=DSU(int(block_ids.max())+1)
    for i,oid in enumerate(obs):
        if oid in obs_seen:dsu.union(int(block_ids[obs_seen[oid]]),int(block_ids[i]))
        else:obs_seen[oid]=i
    mixed_g=np.array([dsu.find(int(b)) for b in block_ids])
    connected=pd.read_csv(p/'test_connected_groups.csv').set_index('source_file').overlap_connected_group.to_dict()
    strict_g=test.source_file.map(connected).to_numpy(int)
    full['mixed_eval_group']=np.r_[np.full(n0,-1),mixed_g]
    full['strict_eval_group']=np.r_[np.full(n0,-1),strict_g]
    full.to_csv(d/'rows.csv',index=False)
    families=pd.Categorical(test.family if 'family' in test else test.source_file.str.split('/').str[0],categories=['other','valve1','valve2']).codes
    balance_y=np.c_[y[pool],families];rows=[]
    for seed in SEEDS:
        for mode,g in [('mixed',mixed_g),('strict',strict_g)]:
            parts,search=choose_groups(balance_y,g,[1/3,2/3],seed,score[pool])
            val,te=pool[parts[0]],pool[parts[1]]
            assert not(set(full.loc[val,'observation_id'])&set(full.loc[te,'observation_id']))
            if mode=='strict':assert not(set(full.loc[val,'source_file'])&set(full.loc[te,'source_file']))
            rows.append(emit(out,'SKAB',mode,seed,{'train':train,'val':val,'test':te,'calibration':cal,'embargo':embargo},y,['anomaly'],
              {'index_unit':'combined_row_normal_first_then_test_metadata_order','task':'normal_only_training_anomaly_detection',
               'class_coverage_exception':'train and calibration intentionally contain only normal; val/test contain both classes',
               'strict_type':'whole_overlap_connected_experiment_groups' if mode=='strict' else 'mixed_experiment_300s_blocks',
               'real_cross_device':False,'normal_training_fixed_across_modes_and_seeds':True,
               'source_clean_normal_rows':n0,'evaluation_mask_file':'SKAB/evaluation_mask.npy',
               'threshold_policy':'fit normal calibration only; val anomaly labels may select models but never fit threshold to test labels',
               'window_policy':'causal windows cannot cross partition, source file, long-gap segment; scores at eligible endpoint',
               'file_families_covered_in_val_and_test':['other','valve1','valve2'],'search':search},scored=score))
    return rows,{'real_device_id_available':False,'test_experiments':34,'overlap_connected_experiment_groups':int(len(np.unique(strict_g))),
       'mixed_connected_timeblock_groups':int(len(np.unique(mixed_g))),
       'selected_task':'normal-only training anomaly detection, confirmed by user',
       'normal_train_rows':len(train),'normal_calibration_rows':len(cal),'embargo_rows':len(embargo),
       'full_class_rule':'both labels required in scored val and test; normal-only train is deliberate'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--clean-root',type=Path,default=ROOT.parent/'three_dataset_clean_v1_20261026'/'data')
    ap.add_argument('--espset-zip',type=Path,default=Path.home()/'Downloads'/'ESPset_reviewed_v2_DATA_CODE_20261026.zip')
    ap.add_argument('--output',type=Path,default=ROOT/'splits');a=ap.parse_args()
    if a.output.exists() and any(a.output.iterdir()):raise SystemExit('Output exists; choose a new --output')
    a.output.mkdir(parents=True,exist_ok=True);catalog=[];feasibility={}
    for name,fn,arg in [('ESPset',espset,a.espset_zip),('ZeMA',zema,a.clean_root),('Cranfield',cranfield,a.clean_root),('SKAB',skab,a.clean_root)]:
        rr,ff=fn(arg,a.output);catalog+=rr;feasibility[name]=ff
        print(name,'created',len(rr),'full-coverage protocol files',flush=True)
    assert len(catalog)==24
    dump(a.output/'catalog.json',catalog);dump(a.output/'feasibility.json',feasibility)
    dump(a.output/'sources.json',{'espset_zip':str(a.espset_zip.resolve()),'three_dataset_clean_root':str(a.clean_root.resolve()),
        'seeds':SEEDS,'classification_target_ratio':[.7,.1,.2],'candidate_count_per_seed_protocol':N_CANDIDATES,
        'strict_holdouts_fixed':'ESPset devices1/9; Cranfield load40; ZeMA combination-disjoint; SKAB experiment-disjoint val/test',
        'no_model_training':True,'no_label_or_sensor_modifications':True})
    flat=[]
    for c in catalog:
        for part,s in c['coverage'].items():flat.append({'dataset':c['dataset'],'protocol':c['protocol'],'seed':c['seed'],
            'partition':part,'rows':s['rows'],'scored_rows':s['scored_rows'],'class_counts':json.dumps(s['class_counts'],ensure_ascii=False)})
    pd.DataFrame(flat).to_csv(a.output/'counts.csv',index=False,encoding='utf-8-sig')
    print('ALL24 CREATED',flush=True)

if __name__=='__main__':main()
