"""Create content binding only after independent raw correspondence checks pass."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent

def fingerprint(p):
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    return {'bytes':p.stat().st_size,'sha256':h}

def main():
    review=R/'integrity_review' if (R/'integrity_review').is_dir() else R.parent/'four_dataset_integrity_review_20261026'
    for n in ['ESPset_source_validation.json','OTHER_source_validation.json']:
        assert json.loads((review/n).read_text(encoding='utf-8'))['status']=='PASS'
    cfg=json.loads((R/'splits/sources.json').read_text(encoding='utf-8'));clean=Path(cfg['three_dataset_clean_root'])
    source_paths={
      'ZeMA':[clean/'zema/schema.json',clean/'zema/y_original.npy',clean/'zema/cycles.csv',*sorted((clean/'zema/channels').glob('*.npy'))],
      'Cranfield':[clean/'cranfield/X_records.npy',clean/'cranfield/y.npy',clean/'cranfield/records.csv',clean/'cranfield/schema.json'],
      'SKAB':[clean/'skab'/n for n in ['normal_X.npy','test_X.npy','normal_clean.csv','test_metadata.csv','test_anomaly.npy','schema.json']],
    }
    obj={'version':'audited_binding_v2_20261026','policy':'Content fingerprints, not filenames; refuse changed source, label, index or normalizer files.',
      'espset_zip':fingerprint(Path(cfg['espset_zip'])),
      'clean_files':{ds:{p.relative_to(clean).as_posix():fingerprint(p) for p in pp} for ds,pp in source_paths.items()},
      'protocol_files':{ds:{p.relative_to(R).as_posix():fingerprint(p) for p in sorted((R/'splits'/ds).rglob('*')) if p.is_file()}
                          for ds in ['ESPset','ZeMA','Cranfield','SKAB']}}
    (R/'data_lock.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DATA LOCK CREATED',flush=True)
if __name__=='__main__':main()
