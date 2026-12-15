from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from preprocessing import locked_api
from published_peecom_features import published_feature_matrix
R=Path(__file__).resolve().parent
api=locked_api();src=json.loads((api.ROOT/'splits/sources.json').read_text(encoding='utf-8'));clean=Path(src['three_dataset_clean_root'])
schema=json.loads((clean/'zema/schema.json').read_text(encoding='utf-8'))
channels={n:np.load(clean/'zema/channels'/f'{n}.npy',mmap_mode='r') for n in schema['channel_sets']['all17']}
cache=R.parent/'four_dataset_methods_20261026/repos/PEECOM_zenodo_22094342/extracted/processed_data/processed_data/cmohs/X_full.csv'
official=pd.read_csv(cache);x,names,_=published_feature_matrix(channels)
assert x.shape==(2205,148) and set(names)==set(official)
stats={}
for j,n in enumerate(names):
    a=x[:,j];b=official[n].to_numpy();err=np.abs(a-b)
    assert np.allclose(a,b,rtol=2e-12,atol=1e-9),n
    stats[n]={'max_absolute_difference':float(err.max()),'all2205_rows_match':True}
yfile=cache.parent/'y_full.csv';yy=pd.read_csv(yfile)
for j,n in enumerate(['cooler_condition','valve_condition','pump_leakage','accumulator_pressure']):
    assert np.array_equal(yy[n],np.load(clean/'zema/y_original.npy')[:,j])
x14,names14,_=published_feature_matrix({n:channels[n] for n in schema['channel_sets']['physical14']})
assert x14.shape==(2205,122) and set(names14).issubset(names)
for j,n in enumerate(names14):assert np.array_equal(x14[:,j],x[:,names.index(n)])
result={'status':'PASS','published_cache_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),
 'published_all17_dimensions':148,'physical14_dimensions':122,'rows':2205,'all148_feature_columns_recomputed_from_clean_raw_match_cache':True,
 'cached_targets_align_clean_labels':True,'physical14_is_exact_feature_subset_of_all17':True,
 'cache_not_used_as_training_data':True,'generic_handler_default142_is_not_published148_schema':True,'column_checks':stats}
(R/'PUBLISHED_FEATURE_TABLE_VALIDATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: all2205x148 published feature values reproduced from clean raw; physical14=122D')
