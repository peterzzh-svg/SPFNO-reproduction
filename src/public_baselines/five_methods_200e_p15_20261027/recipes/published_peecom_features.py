"""Recompute the published148-column schema from untouched native sensor cycles.

The generic source handler uses a DIFFERENT142D default. This view matches the published
X_full.csv column schema; equations use the source handler's arithmetic and epsilon1e-6.
Full row-wise numerical checks are in PUBLISHED_FEATURE_TABLE_VALIDATION.json.
"""
import numpy as np

def published_feature_matrix(channels):
    if not channels:raise ValueError('No channels')
    features={};n=None
    for name,a in channels.items():
        a=np.asarray(a,dtype=np.float64)
        if a.ndim!=2 or not np.isfinite(a).all():raise ValueError('Expected finite cycle by native-time arrays')
        if n is None:n=len(a)
        if len(a)!=n:raise ValueError('Sensor cycle alignment mismatch')
        q=np.percentile(a,[25,75],axis=1)
        for stat,v in [('mean',a.mean(1)),('std',a.std(1)),('min',a.min(1)),('max',a.max(1)),
                       ('rms',np.sqrt((a*a).mean(1))),('median',np.median(a,axis=1)),('q25',q[0]),('q75',q[1])]:
            features[f'{name}_{stat}']=v
    def mean(name):return features[name+'_mean']
    def have(*names):return all(n in channels for n in names)
    for a,b in [('PS1','PS2'),('PS3','PS4'),('PS5','PS6')]:
        if have(a,b):features[f'pressure_diff_{a}_{b}']=mean(a)-mean(b)
    if have('PS1','PS6'):features['pressure_ratio_PS1_PS6']=mean('PS1')/(mean('PS6')+1e-6)
    if have('FS1','FS2'):
        features['flow_balance']=mean('FS1')/(mean('FS2')+1e-6)
        features['flow_diff']=mean('FS1')-mean('FS2')
    if have('TS1','TS2'):features['temp_gradient_cooling']=mean('TS1')-mean('TS2')
    if have('TS3','TS4'):features['temp_gradient_oil']=mean('TS3')-mean('TS4')
    if have('EPS1','CE'):features['power_efficiency']=mean('EPS1')/(mean('CE')+1e-6)
    if have('CE','CP','SE'):features['system_efficiency']=(mean('CE')+mean('CP')+mean('SE'))/3
    if have('PS1','FS1'):features['hydraulic_power']=mean('PS1')*mean('FS1')
    if have('TS1','EPS1'):features['thermal_load']=mean('TS1')*mean('EPS1')
    cols=list(features);x=np.column_stack([features[c] for c in cols])
    if not np.isfinite(x).all():raise ValueError('Invalid derived feature; do not silently impute')
    return x,cols,{'schema':'published8 statistics per sensor + available12 physical proxies','raw_sensor_corrections':False,
                  'synthetic_rows':0,'physical_proxy_units':'original arithmetic; products/ratios are not automatically calibrated SI quantities'}
