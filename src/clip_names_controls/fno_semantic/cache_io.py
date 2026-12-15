import json,hashlib
import numpy as np
from pathlib import Path

def read_cache(path,dataset,target,classes,allow_mock=False):
    with np.load(Path(path),allow_pickle=False) as z:
        v=np.asarray(z['vectors'],dtype=np.float32)
        c=np.asarray(z['class_ids'],dtype=np.int64)
        m=json.loads(str(z['meta_json'].item()))
        provider=str(z['provider'].item())
        if provider not in ('aliyun_real', 'forensic_recovered') and not allow_mock:raise ValueError('synthetic cache prohibited in formal run')
        # Cross-check the metadata, payload and immutable API cache fingerprint.
        # Prevent accidental reuse after a manual edit of class IDs/texts/model.
        if 'fingerprint' in z:
            recorded=str(z['fingerprint'].item())
            computed=hashlib.sha256(json.dumps(m,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            if recorded!=computed:raise ValueError('text cache metadata fingerprint mismatch')
        elif not allow_mock:raise ValueError('text cache fingerprint is missing')
        if 'class_ids' not in m or c.tolist()!=list(m['class_ids']):
            if not allow_mock:raise ValueError('cache metadata class IDs differ from payload')
        if 'texts' in z and 'texts' in m and np.asarray(z['texts']).tolist()!=m['texts']:
            raise ValueError('cache metadata texts differ from payload')
        if m.get('model','') == '' and not allow_mock:raise ValueError('missing text model identifier')
        if m.get('mode') not in ('names','definitions') and not allow_mock:
            raise ValueError('invalid text mode')
        if m['dataset']!=dataset or m['target']!=target:raise ValueError('cache task mismatch')
        if provider == 'forensic_recovered' and m.get('vector_provenance') != 'forensic_validation_score_equations_not_API_output':raise ValueError('missing recovery provenance')
        if v.shape!=(len(c),int(m['dimensions'])) or not np.isfinite(v).all():raise ValueError('bad vectors')
        if sorted(set(c.tolist()))!=list(range(classes)):raise ValueError('cache class IDs mismatch')
        if any(np.linalg.norm(v,axis=1)<1e-8):raise ValueError('zero vectors')
        # New caches bind the numerical payload, not only text metadata.
        # Older v1.2 caches remain readable, but their payloads have no
        # independent integrity proof beyond the file hash in signature.json.
        if 'vectors_sha256' in z:
            actual=hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            if str(z['vectors_sha256'].item())!=actual:
                raise ValueError('text cache numerical vector SHA256 mismatch')
        from .data_io import digest
        return v,c,m,digest(path)


def resolve_knowledge_tier(cache_meta, dataset, target, root=None):
    """Bind a Qwen cache to an audited knowledge tier, or explicitly 'custom'.

    Supports older valid caches which predate the knowledge_tier metadata field
    by matching their original definitions_file_sha256 to actual source bytes.
    Never guesses provenance from a filename or from a text label.
    """
    from pathlib import Path
    from .data_io import digest
    if cache_meta.get('mode') == 'names':
        return 'names'
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    recorded = cache_meta.get('definitions_file_sha256')
    for tier in ('L1_domain','L2_equipment','L3_experiment'):
        path = root/'definitions'/f'{dataset}_{target}__{tier}.json'
        if path.exists() and recorded and digest(path) == recorded:
            annotated = cache_meta.get('knowledge_tier')
            if annotated and annotated != tier:
                raise ValueError('cache knowledge_tier metadata contradicts source definition SHA')
            return tier
    if cache_meta.get('knowledge_tier') in ('L1_domain','L2_equipment','L3_experiment'):
        raise ValueError('cache claims canonical tier but source definition SHA does not match')
    return 'custom'
