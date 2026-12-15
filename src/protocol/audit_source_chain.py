"""Independent raw -> cleaned -> split metadata audit. Does not alter sensor arrays."""
from pathlib import Path
import hashlib, io, json, zipfile, itertools,argparse
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument('dataset',nargs='?',choices=['ESPset','other'],default='ESPset')
parser.add_argument('--split-root',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--work-root',type=Path,default=None)
parser.add_argument('--review-root',type=Path,default=None)
ARGS=parser.parse_args()
R=ARGS.split_root;W=ARGS.work_root or R.parent
O=ARGS.review_root or W/'four_dataset_integrity_review_20261026'
O.mkdir(exist_ok=True)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(name,obj):(O/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def esp():
    src=W/'dataset_full_audit_20261026'/'public_source'
    cfg=json.loads((R/'splits/sources.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(cfg['espset_zip']) as z:
        def arr(n):return np.load(io.BytesIO(z.read('dataset/'+n)),allow_pickle=False)
        manifest=json.loads(z.read('dataset/file_manifest.json'))
        for name,rec in manifest.items():
            assert hashlib.sha256(z.read('dataset/'+name)).hexdigest()==rec['sha256'],name
        ids=arr('original_ids.npy');full=arr('spectrum_full_raw_float32.npy');win=arr('spectrum_window_raw_float32.npy')
        hashes=arr('full_row_sha256.npy');y=arr('labels.npy');dev=arr('esp_ids.npy')
        rss=arr('features/recomputed_rss_float64.npy');rms=arr('features/recomputed_standard_rms_float64.npy')
        supplied=arr('features/provided_public_float64.npy')
        mapping=pd.read_csv(io.BytesIO(z.read('dataset/row_mapping.csv')))
        metadata=json.loads(z.read('dataset/metadata.json'))
        conflict=np.load(io.BytesIO(z.read('dataset/quarantine/label_conflict_457_5477.npz')))
        public=pd.read_csv(src/'features.csv',sep=';')
        assert np.array_equal(public.id,np.arange(6032))
        names=['Normal','Unbalance','Faulty sensor','Rubbing','Misalignment']
        assert np.array_equal(np.array(names)[y],public.label.to_numpy()[ids])
        assert np.array_equal(dev,public.esp_id.to_numpy()[ids])
        cols=['median(8,13)','rms(98,102)','median(98,102)','peak1x','peak2x','a','b']
        assert np.array_equal(supplied,public[cols].to_numpy()[ids])
        assert np.array_equal(win,full[:,100:6200])
        for n,a in [('y',y),('device',dev),('original_id',ids),('group',arr('candidate_group_ids.npy'))]:
            assert np.array_equal(a,np.load(R/'splits/ESPset'/f'{n}.npy'))
        rawhashes=[];seen=0;max_abs=0.;max_rel=0.;source_hash=hashlib.sha256();feature_err=0.
        p=src/'spectrum_download.csv'
        assert p.stat().st_size==1825132400
        with p.open('rb') as f:
            while True:
                lines=list(itertools.islice(f,64))
                if not lines:break
                block=b''.join(lines);source_hash.update(block)
                text=block.decode('ascii').strip().replace('\r','').replace('\n',';')
                a=np.fromstring(text,sep=';',dtype=np.float64).reshape(len(lines),12103)
                assert np.isfinite(a).all() and (a>=0).all()
                hs=[ah(row) for row in a];rawhashes.extend(hs)
                loc=np.flatnonzero((ids>=seen)&(ids<seen+len(a)))
                b=a[ids[loc]-seen]
                assert np.array_equal(full[loc],b.astype(np.float32))
                assert np.array_equal(hashes[loc],np.array(hs)[ids[loc]-seen])
                err=np.abs(full[loc].astype(float)-b)
                max_abs=max(max_abs,float(err.max(initial=0)))
                max_rel=max(max_rel,float(np.max(np.divide(err,np.abs(b),out=np.zeros_like(err),where=b!=0),initial=0)))
                band=b[:,2941:3063];xx=np.arange(1,1101,dtype=float);tc=xx-xx.mean()
                log=np.log(b[:,100:1200]+1e-10);aa=log@tc/(tc@tc);bb=log.mean(1)-aa*xx.mean()
                features=np.column_stack([np.median(b[:,240:390],1),np.sqrt((band**2).sum(1)),np.median(band,1),b[:,3002],b[:,6005],aa,bb])
                assert np.allclose(features,rss[loc],rtol=2e-12,atol=2e-12)
                features[:,1]/=np.sqrt(122)
                assert np.allclose(features,rms[loc],rtol=2e-12,atol=2e-12)
                feature_err=max(feature_err,float(np.max(np.abs(features-rms[loc]),initial=0)))
                for k,oid in enumerate(conflict['original_ids']):
                    if seen<=oid<seen+len(a):assert np.array_equal(conflict['spectrum_full_float64'][k],a[oid-seen])
                seen+=len(a)
                if seen%1024==0:print('ESP source rows',seen,flush=True)
        assert seen==6032 and source_hash.hexdigest()==metadata['public_raw_file_sha256']
        groups={}
        for i,h in enumerate(rawhashes):groups.setdefault(h,[]).append(i)
        conflict_ids={i for rows in groups.values() if len(set(public.label.iloc[rows]))>1 for i in rows}
        assert conflict_ids=={457,5477}
        expected=sorted(min(rows) for rows in groups.values() if not (set(rows)&conflict_ids))
        assert expected==ids.tolist()
        assert len(mapping)==6032 and (mapping.action=='removed_exact_duplicate').sum()==67
        dup={}
        for view,a in [('full_float32',full),('input_window_float32',win)]:
            hh=[ah(row) for row in a];dup[view]=len(hh)-len(set(hh))
            for mode in ['mixed','strict']:
                for seed in [11,22,33]:
                    with np.load(R/f'splits/ESPset/{mode}_seed{seed}.npz') as sp:
                        ss=[set(np.array(hh)[sp[k]]) for k in ['train','val','test']]
                        assert not any(ss[i]&ss[j] for i in range(3) for j in range(i+1,3)),(view,mode,seed)
        result={'status':'PASS','all_6032_source_rows_parsed':seen,'original_csv_sha256':source_hash.hexdigest(),
           'all_retained_full_and_window_arrays_equal_float32_source_cast':True,'all_labels_and_devices_equal_public_metadata':True,
           'all_zip_manifest_files_verified':len(manifest),'all_copied_split_metadata_aligned':True,
           'canonical_dedup_and_conflict_quarantine_rederived':True,'all_recomputed_features_verified_from_original_float64':True,
           'float32_max_absolute_error':max_abs,'float32_max_relative_error_nonzero':max_rel,
           'max_recomputed_feature_difference':feature_err,'duplicate_rows_after_float32_cast':dup,
           'all_6_protocols_no_exact_input_duplicate_leakage':True,
           'label_truth_not_independently_verified':True}
        save('ESPset_source_validation.json',result);print('ESP raw chain PASS',flush=True)

def other():
    clean=W/'three_dataset_clean_v1_20261026'/'data';raw=W/'three_dataset_audit_20261026'
    result={}
    hashes=json.loads((clean/'raw_input_sha256.json').read_text(encoding='utf-8'))
    assert all(sha(raw/p)==h for p,h in hashes.items())
    manifest=json.loads((W/'three_dataset_clean_v1_20261026/file_manifest.json').read_text(encoding='utf-8'))
    # Existing verification.json can be regenerated; immutable sensor/metadata files must still match.
    immutable=0
    for rec in manifest:
        path=rec['path']
        if path.endswith('verification.json'):continue
        expected=rec['sha256']
        assert sha(W/'three_dataset_clean_v1_20261026'/path)==expected,path
        immutable+=1
    dm=json.loads((raw/'download_manifest.json').read_text(encoding='utf-8'))
    for obj in dm['datasets']['Cranfield']['files']:
        b=(raw/'raw/Cranfield'/obj['name']).read_bytes()
        assert hashlib.md5(b).hexdigest()==obj['official_checksum']['value']
    # Check original distribution archives against extracted raw files, byte for byte.
    archive_checks={}
    for ds,folder in [('ZeMA',raw/'raw/ZeMA'),('SKAB',raw/'raw/SKAB-master')]:
        ap=Path(dm['datasets'][ds]['archive']);assert sha(ap)==dm['datasets'][ds]['sha256']
        n=0
        with zipfile.ZipFile(ap) as z:
            for p in folder.rglob('*'):
                if not p.is_file():continue
                rel=p.relative_to(folder).as_posix();name=('SKAB-master/' if ds=='SKAB' else '')+rel
                if name in z.namelist():assert hashlib.sha256(z.read(name)).hexdigest()==sha(p);n+=1
        archive_checks[ds]=n
    for ds,sub,files in [('ZeMA','zema',['y_original.npy','cycles.csv']),('Cranfield','cranfield',['y.npy','records.csv'])]:
        for f in files:
            if f.endswith('.npy'):assert np.array_equal(np.load(clean/sub/f),np.load(R/'splits'/ds/f))
            else:pd.testing.assert_frame_equal(pd.read_csv(clean/sub/f),pd.read_csv(R/'splits'/ds/f))
    p=clean/'skab';normal=pd.read_csv(p/'normal_clean.csv');meta=pd.read_csv(p/'test_metadata.csv')
    sensors=json.loads((p/'schema.json').read_text(encoding='utf-8'))['sensors']
    assert np.array_equal(np.load(p/'normal_X.npy'),normal[sensors].to_numpy())
    orig=pd.read_csv(raw/'raw/SKAB-master/data/anomaly-free/anomaly-free.csv',sep=';')
    assert np.array_equal(np.load(p/'normal_X.npy'),orig.iloc[normal.source_row][sensors].to_numpy())
    rows=pd.read_csv(R/'splits/SKAB/rows.csv',low_memory=False)
    assert np.array_equal(rows.observation_id,np.r_[normal.observation_id,meta.observation_id])
    assert np.array_equal(np.load(R/'splits/SKAB/y.npy'),np.r_[normal.anomaly,meta.anomaly])
    assert np.array_equal(rows.timestamp_unix_s,np.r_[normal.timestamp_unix_s,meta.timestamp_unix_s])
    xx=np.r_[np.load(p/'normal_X.npy'),np.load(p/'test_X.npy')]
    h=[ah(row) for row in xx];groups={}
    for i,key in enumerate(h):groups.setdefault(key,[]).append(i)
    sensor_only_leaks=[]
    for mode in ['mixed','strict']:
        for seed in [11,22,33]:
            with np.load(R/f'splits/SKAB/{mode}_seed{seed}.npz') as sp:
                ss={k:set(np.array(h)[sp[k]]) for k in ['train','calibration','val','test']}
                sensor_only_leaks.append({'mode':mode,'seed':seed,'counts':{f'{a}__{b}':len(ss[a]&ss[b]) for a,b in itertools.combinations(ss,2)}})
    timing={}
    for name,d in [('normal',normal),('test',meta)]:
        delta=[];longest=[]
        for _,g in d.groupby('source_file',sort=False):
            dt=np.diff(g.timestamp_unix_s);delta.extend(dt.tolist())
            lengths=np.unique(np.cumsum(np.r_[True,(dt>1)|(np.diff(g.source_row)!=1)]),return_counts=True)[1]
            longest.append(int(lengths.max()))
        values,counts=np.unique(delta,return_counts=True)
        timing[name]={'timestamp_delta_counts':{str(int(v)):int(c) for v,c in zip(values,counts)},'max_strict_1hz_consecutive_points':max(longest)}
    result={'status':'PASS','raw_files_unchanged':len(hashes),'immutable_clean_package_files_verified':immutable,
      'Cranfield_files_match_official_MD5':14,'raw_archives_match_extracted_file_counts':archive_checks,
      'split_metadata_equal_clean_metadata':True,'skab_normal_X_independently_matches_original_rows':True,
      'skab_observation_and_label_order_matches_split_metadata':True,'skab_sensor_vector_only_cross_partition_overlaps':sensor_only_leaks,
      'skab_timing':timing}
    save('OTHER_source_validation.json',result);print('OTHER source chain PASS',flush=True)

if __name__=='__main__':
    if ARGS.dataset=='other':other()
    else:esp()
