import numpy as np
from sklearn.preprocessing import StandardScaler
from common import PROTOCOL,SOURCES

FEATURES24=['mean','std','rms','peak','peak_to_peak','skewness','excess_kurtosis','crest_factor','impulse_factor','shape_factor','clearance_factor','energy','spectral_energy','spectral_centroid_order','spectral_bandwidth_order','spectral_entropy','main_frequency_order','main_amplitude','low_energy_ratio','mid_energy_ratio','high_energy_ratio','above_2x_energy_ratio','low_mid_energy_ratio','log_spectral_slope']

def descriptors(x):
    x=np.asarray(x,dtype=np.float64);assert x.ndim==2 and x.shape[1]==6100
    eps=1e-12;mu=x.mean(1);sd=x.std(1);a=np.abs(x);peak=a.max(1);rms=np.sqrt((x*x).mean(1));ma=a.mean(1)
    central=x-mu[:,None];z=central/np.maximum(sd[:,None],eps)
    # Input is already an order spectrum: do not FFT the spectrum a second time.
    frequency=(np.arange(x.shape[1])+100+1)/3003.
    power=x*x;energy=power.sum(1);prob=power/np.maximum(energy[:,None],eps)
    centroid=prob@frequency;bandwidth=np.sqrt((prob*(frequency[None,:]-centroid[:,None])**2).sum(1))
    entropy=-(prob*np.log(np.maximum(prob,eps))).sum(1)/np.log(x.shape[1]);main=a.argmax(1)
    low=power[:,frequency<.5].sum(1);mid=power[:,(frequency>=.5)&(frequency<1.5)].sum(1);high=power[:,frequency>=1.5].sum(1)
    ratio=lambda u,v:u/np.maximum(v,eps)
    f=frequency-frequency.mean();slope=(np.log(np.maximum(a,eps))@f)/(f@f)
    columns=[mu,sd,rms,peak,np.ptp(x,axis=1),(z**3).mean(1),(z**4).mean(1)-3,ratio(peak,rms),ratio(peak,ma),ratio(rms,ma),ratio(peak,np.sqrt(a).mean(1)**2),energy,np.trapezoid(power,frequency,axis=1),centroid,bandwidth,entropy,frequency[main],a[np.arange(len(x)),main],ratio(low,energy),ratio(mid,energy),ratio(high,energy),ratio(power[:,frequency>=2].sum(1),energy),ratio(low,mid),slope]
    result=np.stack(columns,axis=1);assert result.shape[1]==24 and np.isfinite(result).all()
    return result

def load_deep_views(task):
    from preprocessing import locked_api,load_expert_variant
    api=locked_api(PROTOCOL);expert=load_expert_variant(api,'recomputed_rss_float64',SOURCES['espset_zip']);d={};stats={}
    for part in ['train','val','test']:
        v=api.load_partition('ESPset',task['protocol'],task['seed'],part,normalize=False,**SOURCES)
        raw=np.asarray(v['X'],dtype=np.float64)
        stats[part]=np.concatenate([descriptors(raw),expert[v['indices']]],axis=1)
        signal=(raw-raw.mean(1,keepdims=True))/np.maximum(raw.std(1,keepdims=True),1e-12)
        v['X']=signal.astype(np.float32);v['y']=v['y'].astype(np.int64);d[part]=v
        assert stats[part].shape[1]==31 and set(np.unique(v['y']))==set(range(5))
    scaler=StandardScaler().fit(stats['train'])
    for part,v in d.items():
        v['X']=np.concatenate([v['X'],scaler.transform(stats[part]).astype(np.float32)],axis=1)[:,:,None]
        assert np.isfinite(v['X']).all()
    return d,scaler
