"""Bind protocol indices to audited source file content, independent of file location."""
from pathlib import Path
from functools import lru_cache
import hashlib,json

@lru_cache(maxsize=256)
def _digest(path,size,mtime_ns,ctime_ns):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check_file(path,expected):
    p=Path(path).resolve();s=p.stat()
    if s.st_size!=expected['bytes'] or _digest(str(p),s.st_size,s.st_mtime_ns,s.st_ctime_ns)!=expected['sha256']:
        raise ValueError(f'Audited data fingerprint mismatch: {p}. Use the declared cleaned data version; do not reuse old caches.')

def lock(root):
    p=Path(root)/'data_lock.json'
    if not p.is_file():raise ValueError('Missing data_lock.json; use the audited split package.')
    return json.loads(p.read_text(encoding='utf-8'))

def verify_protocol(root,dataset):
    rec=lock(root)
    for path,h in rec['protocol_files'][dataset].items():check_file(Path(root)/path,h)

def verify_sources(root,dataset,clean_root,espset_zip):
    rec=lock(root)
    if dataset=='ESPset':check_file(espset_zip,rec['espset_zip'])
    else:
        for path,h in rec['clean_files'][dataset].items():check_file(Path(clean_root)/path,h)

def verify_data_binding(root,clean_root=None,espset_zip=None):
    root=Path(root);cfg=json.loads((root/'splits/sources.json').read_text(encoding='utf-8'))
    for ds in ['ESPset','ZeMA','Cranfield','SKAB']:
        verify_protocol(root,ds)
        verify_sources(root,ds,clean_root or cfg['three_dataset_clean_root'],espset_zip or cfg['espset_zip'])
    return {'status':'PASS','datasets':4,'source_versions':'ESPset reviewed-v2; three datasets conservative_clean_v1',
            'split_seeds':[11,22,33],'old_split_or_scaler_fallback':False}
