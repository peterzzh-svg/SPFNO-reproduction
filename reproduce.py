"""Portable entry point for the archived SP-FNO experiments.

Metrics are recomputed from predictions. Inference actually executes the model.
Training starts a new run and never substitutes archived scores for training.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, subprocess, sys, time, collections, shutil
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metric(y,p,k):
    y=np.asarray(y,dtype=np.int64);p=np.asarray(p,dtype=np.int64)
    cm=np.bincount(y*k+p,minlength=k*k).reshape(k,k)
    tp=cm.diagonal();den=cm.sum(0)+cm.sum(1)
    f=np.divide(2*tp,den,out=np.zeros(k,dtype=float),where=den>0)
    return float(f.mean()),float((y==p).mean())
def selected(config,a):
    runs=config['runs']
    for key in ['dataset','target','protocol','method','seed']:
        v=getattr(a,key,None)
        if v is not None:runs=[r for r in runs if r[key]==v]
    if not runs:raise ValueError('No experiment matches the requested filters')
    return runs
def predictions(path):
    with np.load(path,allow_pickle=False) as z:
        y=np.array(z['y']);ids=np.array(z['indices'])
        if 'pred' in z:p=np.array(z['pred'])
        else:
            scores=np.array(z['scores']);p=scores.argmax(1)
            if 'classes' in z:p=np.array(z['classes'])[p]
        return y,p,ids
def table_metrics(runs,assets,out):
    rows=[]
    for r in runs:
        y,p,ids=predictions(assets/r['test_predictions'])
        f,acc=metric(y,p,r['classes'])
        original=read(assets/r['result'])
        reference=original.get('test',original.get('metrics',{}).get('test',{}))
        old=reference.get('macro_f1')
        if old is not None and abs(f-float(old))>1e-10:
            raise ValueError(f"Archived metric differs from recomputed predictions: {r['id']}")
        rows.append({**{k:r[k] for k in ['dataset','target','method','protocol','seed']},'macro_f1':f*100,'accuracy':acc*100,'records':len(y)})
    out.mkdir(parents=True,exist_ok=True)
    with (out/'per_run_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    grouped=collections.defaultdict(list)
    for x in rows:grouped[(x['dataset'],x['method'],x['protocol'],x['target'])].append(x['macro_f1'])
    summary=[]
    for key,values in sorted(grouped.items()):
        summary.append(dict(zip(['dataset','method','protocol','target'],key),mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None,seeds=len(values)))
    # ZeMA overall scores: average the four tasks within each seed first, then
    # calculate the mean/sample standard deviation across the three seeds.
    per_seed=collections.defaultdict(list)
    for x in rows:
        if x['dataset']=='ZeMA':per_seed[(x['method'],x['protocol'],x['seed'])].append(x['macro_f1'])
    overall=collections.defaultdict(list)
    for (method,protocol,seed),values in per_seed.items():
        if len(values)==4:overall[(method,protocol)].append(float(np.mean(values)))
    for (method,protocol),values in sorted(overall.items()):
        summary.append(dict(dataset='ZeMA',method=method,protocol=protocol,target='four_task_mean',mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None,seeds=len(values)))
    write(out/'table_summary.json',summary)
    if (assets/'paper_expected.json').exists() and len(runs)==config_run_count():
        expected=read(assets/'paper_expected.json');got={(x['dataset'],x['method'],x['protocol'],x['target']):x for x in summary}
        for e in expected:
            g=got[tuple(e[k] for k in ['dataset','method','protocol','target'])]
            for field in ['mean','sample_std']:
                if f"{g[field]:.2f}"!=e[field]:raise ValueError(f'Paper cell mismatch: {e}, actual {g}')
        write(out/'paper_table_validation.json',{'matched_summary_cells':len(expected)*2,'status':'PASS'})
    print(f'Recomputed {len(rows)} recorded runs; wrote {len(summary)} summaries to {out}',flush=True)
    return rows,summary

def config_run_count():return int(read(ROOT/'configs/experiments.json')['expected_run_count'])

def add_core():
    sys.path.insert(0,str(ROOT/'src/new/clip_code'))
    from fno_semantic.original_fno import MainFNO
    from fno_semantic.clip_similarity import CLIPICon,make_class_prototypes
    return MainFNO,CLIPICon,make_class_prototypes

def load_model(r,assets,device):
    import torch
    MainFNO,CLIPICon,make=add_core()
    weight=next((w for w in r['weights'] if w['original_name']=='best.pt'),None)
    if not weight:raise FileNotFoundError('No retained checkpoint for '+r['id'])
    if digest(assets/weight['file'])!=weight['sha256']:raise ValueError('Checkpoint SHA256 mismatch')
    st=torch.load(assets/weight['file'],map_location='cpu',weights_only=True)
    fno=MainFNO(r['dataset'],14 if r['dataset']=='ZeMA' else 1,r['classes'])
    icon=CLIPICon(1536,1024)
    fno.load_state_dict(st['model'],strict=True);icon.load_state_dict(st['icon'],strict=True)
    bank=assets/'prototypes/recovered'/f"{r['dataset']}_{r['target']}_validation_equations_prototypes.npz"
    with np.load(bank,allow_pickle=False) as z:
        if str(z['provenance'])!='forensic_validation_score_equations_not_API_output':raise ValueError('Unexpected prototype provenance')
        prototype=make(torch.from_numpy(z['vectors']),torch.from_numpy(z['class_ids']))
    return fno.to(device).eval(),icon.to(device).eval(),prototype.to(device)

def prepared_path(r,assets):
    return assets/'datasets'/r['dataset']/'prepared'/f"{r['dataset']}_{r['target']}_{r['protocol']}_s{r['seed']}.npz"

def inference(runs,assets,out,a):
    import torch
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable. Use --device cpu for correctness checks.')
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    reports=[]
    for r in runs:
        if r['method']!='CLIP_L1_domain_symmetric':continue
        model,icon,proto=load_model(r,assets,a.device)
        with np.load(prepared_path(r,assets),allow_pickle=False) as z:
            X=np.array(z['test_X']);y=np.array(z['test_y']);ids=np.array(z['test_indices'])
            parents=np.array(z['test_parent_record']) if 'test_parent_record' in z else None
        if a.limit:
            ids=ids[:a.limit]
            if parents is None:X,y=X[:a.limit],y[:a.limit]
            else:
                ix=np.isin(parents,ids);X,y,parents=X[ix],y[ix],parents[ix]
        prob=[];start=time.perf_counter()
        with torch.inference_mode():
            for i in range(0,len(X),a.batch):
                h=model.features(torch.from_numpy(X[i:i+a.batch]).to(a.device))
                logits=icon.encode_signal(h)@proto.T/.07
                prob.append(torch.softmax(logits,dim=-1).cpu().numpy())
        prob=np.concatenate(prob)
        if parents is not None:
            unique,inv=np.unique(parents,return_inverse=True)
            p=np.zeros((len(unique),r['classes']),dtype=np.float64);np.add.at(p,inv,prob)
            prob=p/np.bincount(inv)[:,None]
            y=np.array([y[np.flatnonzero(parents==k)[0]] for k in unique]);ids=unique
        pred=prob.argmax(1)
        old_y,old_pred,old_ids=predictions(assets/r['test_predictions'])
        lookup={str(k):int(v) for k,v in zip(old_ids,old_pred)}
        changed=sum(int(p)!=lookup[str(k)] for k,p in zip(ids,pred))
        report={'id':r['id'],'records':len(y),'changed_predictions':changed,'macro_f1':metric(y,pred,r['classes'])[0]*100,'seconds':time.perf_counter()-start,
                'prototype_provenance':'forensic_validation_score_equations_not_API_output','limited_correctness_check':bool(a.limit)}
        reports.append(report);print(json.dumps(report),flush=True)
        if changed:raise ValueError('Checkpoint inference differs from archived predictions')
        dest=out/r['id'];dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'test_predictions.npz',y=y,pred=pred,scores=prob,indices=ids)
        del model,icon,proto
        if a.device=='cuda':torch.cuda.empty_cache()
    if not reports:raise ValueError('Inference mode supports the main SP-FNO checkpoints. Use metrics mode for every reported baseline/ablation.')
    write(out/'inference_validation.json',reports)

def recovered_cache(r,assets,out):
    source=assets/'prototypes/recovered'/f"{r['dataset']}_{r['target']}_validation_equations_prototypes.npz"
    with np.load(source,allow_pickle=False) as z:
        vectors=np.array(z['vectors']);ids=np.array(z['class_ids']);texts=np.array(z['texts'])
        meta=json.loads(str(z['original_meta_json'].item()))
    meta['vector_provenance']='forensic_validation_score_equations_not_API_output'
    target=out/'recovered_caches'/f"{r['dataset']}_{r['target']}_L1.npz";target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,vectors=vectors,class_ids=ids,texts=texts,meta_json=np.array(json.dumps(meta,ensure_ascii=False)),
                        provider=np.array('forensic_recovered'),
                        fingerprint=np.array(hashlib.sha256(json.dumps(meta,sort_keys=True,ensure_ascii=False).encode()).hexdigest()),
                        vectors_sha256=np.array(hashlib.sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest()))
    return target

def train(runs,assets,out,a):
    trained=0
    for r in runs:
        if r['family']=='public_baseline':continue
        root=ROOT/'src/new/clip_code'
        if r['method']=='FNO' or r['method']=='CE_L1_domain':
            root=ROOT/'src/new/ce_code';module='scripts.train_fno_semantic'
            options=['--semantic-weight','0' if r['method']=='FNO' else '0.2']
        else:module='scripts.train_fno_clip';options=['--objective','mixed' if r['method']=='CLIP_L1_domain_mixed' else 'symmetric']
        cmd=[sys.executable,'-m',module,'--prepared',str(prepared_path(r,assets)),
             '--out',str(out/'new_training'/r['id']),'--epochs',str(a.epochs),'--patience',str(a.patience),
             '--batch','32','--lr','0.001','--device',a.device]+options
        if r['method']!='FNO':
            if a.cache:cache=Path(a.cache).resolve()
            elif r['method'] in ['CE_L1_domain','CLIP_L1_domain_mixed','CLIP_L1_domain_symmetric']:
                cache=recovered_cache(r,assets,out)
            else:
                raise FileNotFoundError('This historical text-vector cache was not retained. Supply --cache with a verified bank. The corresponding original training code is provided; no fabricated bank or archived score is used.')
            cmd+=['--cache',str(cache)]
        env=dict(os.environ,PYTHONPATH=str(root),CUBLAS_WORKSPACE_CONFIG=':4096:8')
        print('Starting NEW training:',r['id'],flush=True)
        subprocess.run(cmd,cwd=root,env=env,check=True)
        trained+=1
    if not trained:raise ValueError('No trainable SP-FNO/ablation selected. Use --mode baseline for public comparisons.')

def link_file(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        try:os.link(source,target)
        except OSError:shutil.copy2(source,target)

def prepare_baselines(assets,out):
    runtime=out/'baseline_runtime';protocol=runtime/'protocol';clean=runtime/'clean'
    for f in (ROOT/'src/protocol').glob('*.py'):link_file(f,protocol/f.name)
    lock={'protocol_files':{},'clean_files':{}}
    manifest=read(assets/'manifest.json')['assets']
    for ds in ['Cranfield','ESPset','ZeMA']:
        lock['protocol_files'][ds]={};lock['clean_files'][ds]={}
        base=assets/'datasets'/ds
        for p in (base/'locked_splits').rglob('*'):
            if p.is_file():
                rel=Path('splits')/ds/p.relative_to(base/'locked_splits');link_file(p,protocol/rel)
                lock['protocol_files'][ds][rel.as_posix()]=manifest[p.relative_to(assets).as_posix()]
        for p in (base/'clean').rglob('*'):
            if p.is_file():
                rel=Path(ds.lower())/p.relative_to(base/'clean');link_file(p,clean/rel)
                lock['clean_files'][ds][rel.as_posix()]=manifest[p.relative_to(assets).as_posix()]
    esp=assets/'datasets/ESPset/ESPset_reviewed_v2_DATA_CODE_20261026.zip'
    lock['espset_zip']=manifest[esp.relative_to(assets).as_posix()]
    write(protocol/'data_lock.json',lock)
    write(protocol/'splits/sources.json',{'three_dataset_clean_root':str(clean.resolve()),'espset_zip':str(esp.resolve())})
    return runtime,esp

def baseline(runs,assets,out,a):
    runtime,esp=prepare_baselines(assets,out)
    completed=0
    for r in runs:
        if r['family']!='public_baseline':continue
        if r['method']=='MantisHead':
            location=Path(a.mantis_checkpoint).resolve() if a.mantis_checkpoint else runtime/'checkpoints/MantisV2'
            if not all((location/name).is_file() for name in ['config.json','model.safetensors','WEIGHT_LOCK.json']):
                raise FileNotFoundError('The shared MantisV2 backbone is not in the retained asset package. See docs/BASELINES.md, retrieve the recorded revision, and pass --mantis-checkpoint PATH.')
        folder={'DeepFusion':'deepfusion_extension_20261027','LightGBM':'lightgbm_extension_20261027','InceptionTime':'inception_lrfix_20261027'}.get(r['method'],'five_methods_200e_p15_20261027')
        source=ROOT/'src/public_baselines'/folder
        record=read(assets/r['result']);task=dict(record['task']);task['project_root']=str(source)
        task['worker_script']=str(source/'worker.py');task['max_epochs']=a.epochs;task['patience']=a.patience
        task['historical_implementation_source_digest']=task.get('implementation_source_digest')
        h=hashlib.sha256()
        for p in sorted(source.glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
        task['implementation_source_digest']=h.hexdigest()
        if a.device=='cpu':task['resource']='cpu'
        # Run each baseline in a clean process because archived modules share
        # names (common, worker, model). Preserve the original model code.
        cmd=[sys.executable,str(ROOT/'baseline_worker.py'),'--source',str(source),'--runtime',str(runtime),'--esp',str(esp),'--task',json.dumps(task)]
        if a.smoke:cmd+=['--smoke']
        env=dict(os.environ,SPFNO_DEVICE=a.device)
        if a.upstream_dir:env['SPFNO_UPSTREAM_DIR']=str(Path(a.upstream_dir).resolve())
        if a.mantis_checkpoint:env['SPFNO_MANTIS_CHECKPOINT']=str(Path(a.mantis_checkpoint).resolve())
        subprocess.run(cmd,env=env,check=True)
        completed+=1
    if not completed:raise ValueError('No public baseline selected. Choose a baseline --method listed in docs/BASELINES.md.')

def verify_assets(assets,a):
    manifest=read(assets/'manifest.json')['assets'];missing=[];bad=[]
    for rel,item in manifest.items():
        p=assets/rel
        if not p.is_file():missing.append(rel)
        elif p.stat().st_size!=item['bytes']:bad.append(rel)
        elif a.full_hash and digest(p)!=item['sha256']:bad.append(rel)
    report={'files':len(manifest),'missing':missing,'mismatched':bad,'hash_checked':a.full_hash}
    print(json.dumps(report,indent=2))
    if missing or bad:raise ValueError('Asset verification failed')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['doctor','paper','metrics','inference','train','baseline','prepare-baselines','figures','analyses','latency'],default='paper')
    p.add_argument('--assets-dir',default=os.environ.get('SPFNO_ASSETS_DIR',str(ROOT/'assets')))
    p.add_argument('--out',default=str(ROOT/'outputs'));p.add_argument('--all',action='store_true')
    p.add_argument('--dataset',choices=['Cranfield','ESPset','ZeMA']);p.add_argument('--target');p.add_argument('--protocol',choices=['mixed','strict'])
    p.add_argument('--method');p.add_argument('--seed',type=int,choices=[11,22,33]);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch',type=int,default=8);p.add_argument('--threads',type=int,default=2);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--full-hash',action='store_true');p.add_argument('--epochs',type=int,default=200);p.add_argument('--patience',type=int,default=15)
    p.add_argument('--cache');p.add_argument('--smoke',action='store_true')
    p.add_argument('--upstream-dir',help='External author repositories for Hydra/MultiRocket and optional Mantis source')
    p.add_argument('--mantis-checkpoint',help='External MantisV2 directory containing config, model and WEIGHT_LOCK.json')
    a=p.parse_args();assets=Path(a.assets_dir).resolve();out=Path(a.out).resolve()
    if a.batch<1 or a.threads<1 or a.epochs<1 or a.patience<1 or a.limit<0:p.error('Batch, threads, epochs and patience must be positive; limit must be nonnegative.')
    if out.is_relative_to(assets):p.error('Choose --out outside the read-only asset directory.')
    if not (assets/'manifest.json').is_file():p.error('Download the Baidu asset folder listed in configs/assets.json, then pass --assets-dir PATH. The author upload link may still be pending.')
    config=read(ROOT/'configs/experiments.json');runs=selected(config,a)
    manifest=read(assets/'manifest.json')
    if manifest['runs']!=config['runs']:raise ValueError('The asset package and code experiment manifests do not match.')
    if a.mode=='doctor':verify_assets(assets,a)
    elif a.mode=='paper':
        verify_assets(assets,a)
        table_metrics(runs,assets,out)
        from paper_support import deployment_archive,figures
        deployment_archive(assets,out);figures(assets,out/'figures')
    elif a.mode=='metrics':table_metrics(runs,assets,out)
    elif a.mode=='inference':inference(runs,assets,out,a)
    elif a.mode=='train':train(runs,assets,out,a)
    elif a.mode=='baseline':baseline(runs,assets,out,a)
    elif a.mode=='prepare-baselines':print(prepare_baselines(assets,out)[0])
    elif a.mode in ['figures','analyses','latency']:
        from paper_support import figures,reconstruct_analyses,latency
        if a.mode=='figures':figures(assets,out/'figures')
        elif a.mode=='analyses':reconstruct_analyses(runs,assets,out,a)
        else:latency(runs,assets,out,a)
if __name__=='__main__':main()
