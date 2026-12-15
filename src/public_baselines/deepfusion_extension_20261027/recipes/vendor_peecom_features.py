"""Extract two reviewed arithmetic methods; never execute the original data pipeline."""
from pathlib import Path
import ast,hashlib,json,textwrap
R=Path(__file__).resolve().parent
p=R.parent/'four_dataset_methods_20261026/repos/PEECOM_zenodo_22094342/extracted/src/src/loader/handlers.py'
s=p.read_text(encoding='utf-8');methods=[]
for c in ast.parse(s).body:
    if isinstance(c,ast.ClassDef) and c.name=='TextSensorHandler':
        for f in c.body:
            if isinstance(f,ast.FunctionDef) and f.name in ['_extract_features_from_sensors','_add_physics_domain_features']:
                methods.append((f.name,ast.get_source_segment(s,f),f.lineno,f.end_lineno))
assert len(methods)==2
header='''"""Feature arithmetic from PEECOM https://doi.org/10.5281/zenodo.22094342.
Provenance in PEECOM_FEATURE_PROVENANCE.json. Data loaders and corrections excluded.
"""
from __future__ import annotations
import logging,warnings
import numpy as np
import pandas as pd
from scipy import stats
def tqdm(values,**kwargs):return values
class _FeatureCore:
    def __init__(self):
        self.config={}
        self.logger=logging.getLogger('peecom_clean_features')
'''
body='\n\n'.join(textwrap.indent(t,'    ') for _,t,_,_ in methods)
footer='''

def clean_feature_matrix(channels):
    if not channels or any(np.asarray(v).ndim!=2 or not np.isfinite(v).all() for v in channels.values()):
        raise ValueError('Expected finite native-rate cycle arrays')
    before={k:np.asarray(v).copy() for k,v in channels.items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        frame=_FeatureCore()._extract_features_from_sensors(channels)
    repaired=[]
    for col in frame:
        bad=~np.isfinite(frame[col].to_numpy())
        if bad.any():
            sensor=col.split('_')[0]
            constant=np.ptp(channels[sensor],axis=1)==0 if sensor in channels else np.zeros(len(frame),bool)
            if not (col.endswith(('_skew','_kurtosis')) and np.all(constant[bad])):
                raise ValueError(f'Unexpected undefined feature: {col}')
            frame.loc[bad,col]=0.
            repaired.append({'feature':col,'rows':np.flatnonzero(bad).tolist(),'reason':'constant-cycle skew/kurtosis defined as0; raw unchanged'})
    assert all(np.array_equal(before[k],channels[k]) for k in channels)
    return frame.to_numpy(np.float64),list(frame.columns),{'constant_moment_convention':repaired,'raw_sensor_corrections':False,'synthetic_rows':0}
'''
(R/'reference').mkdir(exist_ok=True)
(R/'reference/peecom_generic142_reference.py').write_text(header+body+footer,encoding='utf-8')
(R/'PEECOM_FEATURE_PROVENANCE.json').write_text(json.dumps({'source':str(p.resolve()),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
   'methods':[{'name':n,'start':a,'end':b} for n,_,a,b in methods],
   'excluded':['process_all dummy generator','sensor corrections','global imputation','original splitters']},ensure_ascii=False,indent=2),encoding='utf-8')
print('VENDORED FEATURE ARITHMETIC ONLY')
