from pathlib import Path
import io,json,zipfile,hashlib
import numpy as np

R=Path(__file__).resolve().parent
S=R/'splits'
def dump(p,j):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf-8')
def pool(m,v,idx):
    mu=m[idx].mean(0);var=(v[idx]+(m[idx]-mu)**2).mean(0);sd=np.sqrt(np.maximum(var,0))
    return {'mean':np.atleast_1d(mu).tolist(),'std':np.atleast_1d(np.where(sd<1e-12,1.,sd)).tolist(),
       'constant':np.atleast_1d(sd<1e-12).tolist()}
def main():
    src=json.loads((S/'sources.json').read_text(encoding='utf-8'));clean=Path(src['three_dataset_clean_root'])
    catalog=json.loads((S/'catalog.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(src['espset_zip']) as z:
        x=np.load(io.BytesIO(z.read('dataset/spectrum_window_raw_float32.npy')),allow_pickle=False)
        expert=np.load(io.BytesIO(z.read('dataset/features/recomputed_standard_rms_float64.npy')),allow_pickle=False)
    cm=np.load(clean/'cranfield/X_records.npy',mmap_mode='r',allow_pickle=False)
    cm_mean=cm.mean(1);cm_var=cm.var(1)
    sk=np.r_[np.load(clean/'skab/normal_X.npy'),np.load(clean/'skab/test_X.npy')]
    zsc=json.loads((clean/'zema/schema.json').read_text(encoding='utf-8'));zstats={}
    for name in zsc['channel_sets']['all17']:
        a=np.load(clean/'zema/channels'/f'{name}.npy',mmap_mode='r',allow_pickle=False)
        zstats[name]=(a.mean(1),a.var(1))
    for c in catalog:
        split=np.load(S/c['index_file'],allow_pickle=False);ids=split['train']
        common={'fit_partition':'train','train_rows':len(ids),'train_indices_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),
            'dataset':c['dataset'],'protocol':c['protocol'],'seed':c['seed']}
        if c['dataset']=='ESPset':
            scale=float(np.quantile(x[ids,::16],.99));assert scale>0
            common.update({'spectrum_transform':'log1p(raw / train_q99_scale)','spectrum_train_q99_scale':scale,
              'q99_source':'training rows only, every 16th frequency bin; consistent with reviewed-v2 loader',
              'expert_variant':'recomputed_standard_rms_float64',
              'expert':pool(expert,np.zeros_like(expert),ids)})
        elif c['dataset']=='Cranfield':common.update({'channels':['setpoint','position_error','current'],'per_channel':pool(cm_mean,cm_var,ids)})
        elif c['dataset']=='ZeMA':common.update({'per_variable':{n:pool(m,v,ids) for n,(m,v) in zstats.items()},
             'fit_uses_all_training_cycles':'stable subset must refit using its own training indices if selected'})
        else:common.update({'per_channel':pool(sk,np.zeros_like(sk),ids),'threshold_fit_partition':'calibration, never test'})
        dump(S/c['dataset']/'normalizers'/f"{c['protocol']}_seed{c['seed']}.json",common)
    print('24 training-only normalizers fitted; no model training',flush=True)
if __name__=='__main__':main()
