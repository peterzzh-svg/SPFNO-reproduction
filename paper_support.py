"""Rebuild numerical figures and deployment summaries from documented assets."""
from pathlib import Path
import json, time
import numpy as np
TASKS=[('Cranfield','main'),('ESPset','main')]+[('ZeMA',t) for t in ['cooler','valve','pump','accumulator']]
MAIN='CLIP_L1_domain_symmetric';MIXED='CLIP_L1_domain_mixed'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')

def deployment_archive(assets,out):
    report=read(assets/'deployment/results_recovered_full.json');rows=[]
    for case in report['cases']:
        one=next(m for m in case['measurements'] if m['batch_records']==1)
        batch=next(m for m in case['measurements'] if m['batch_records']==32)
        values=np.asarray(one['host_gpu_host_batch_ms']['values'])
        calls=np.asarray(one['individual_host_gpu_host_batch_ms']['values'])
        batch_ms=np.asarray(batch['host_gpu_host_batch_ms']['values'])
        rows.append(dict(dataset=case['dataset'],parameters_M=case['active_learned_real_scalar_parameters']/1e6,
                         latency_mean_ms=float(values.mean()),latency_sample_sd_ms=float(values.std(ddof=1)),
                         latency_P95_ms=float(np.percentile(calls,95)),
                         throughput_records_s=float(32000/batch_ms.mean()),
                         peak_allocated_MB=float(batch['peak_allocated_MiB']*1024**2/1e6)))
    reference=read(assets/'reports/deployment_summary_from_recorded_timings.json')['rows']
    for row in rows:
        expected=next(x for x in reference if x['dataset']==row['dataset'])
        for key in ['latency_mean_ms','latency_sample_sd_ms']:
            if not np.isclose(row[key],expected[key],atol=1e-10,rtol=0):raise ValueError('Recorded deployment statistic mismatch')
    write(out/'deployment_summary_from_recorded_timings.json',{'source':'Original recorded timings; this is not a new hardware measurement','rows':rows,'validation':{'status':'PASS','mean_sd_values_checked':len(rows)*2}})
    return rows

def figures(assets,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.size':9})
    out.mkdir(parents=True,exist_ok=True)
    raw=read(assets/'analyses/prototype_cosine_geometry.json')
    banks={}
    for ds,target in TASKS:
        for tier in ['L1','L2','L3']:
            candidates=[v for k,v in raw.items() if k.startswith(f'{ds}_{target}_') and f'_{tier}_' in k]
            if len(candidates)!=1:raise ValueError(f'Expected one geometry bank: {ds}/{target}/{tier}')
            banks[ds,target,tier]=np.asarray(candidates[0]['cosine_matrix'])
    fig=plt.figure(figsize=(10,7),layout='constrained');gs=fig.add_gridspec(2,3)
    for j,tier in enumerate(['L1','L2','L3']):
        ax=fig.add_subplot(gs[0,j]);g=banks['Cranfield','main',tier]
        ax.pcolormesh(g,vmin=0,vmax=1,cmap='Blues',rasterized=False);ax.invert_yaxis();ax.set_aspect('equal')
        ax.set_title(tier);ax.set_xlabel('Fault class');ax.set_ylabel('Fault class')
    ax=fig.add_subplot(gs[1,:]);means={}
    for j,tier in enumerate(['L1','L2','L3']):
        values=[]
        for ds,target in TASKS:
            g=banks[ds,target,tier];values.append(float(g[~np.eye(len(g),dtype=bool)].mean()))
        means[tier]=values;ax.bar(np.arange(6)+(j-1)*.25,values,width=.25,label=tier)
    ax.set(xticks=range(6),xticklabels=['Cranfield','ESPset','Cooler','Valve','Pump','Accumulator'],ylabel='Mean interclass cosine',ylim=(0,1));ax.legend()
    fig.savefig(out/'Fig5_prototype_geometry.pdf');plt.close(fig)
    write(out/'Fig5_values.json',means)
    rows=read(assets/'analyses/loss_representation_analysis.json')['runs']
    metrics=['linear_label_CKA','class_balanced_source_val_to_test_centroid_gap','class_balanced_positive_alignment_squared_distance']
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained');matrices={}
    for ax,key,title in zip(axes,metrics,['Label CKA','Domain gap','Class alignment']):
        matrix=np.array([[next(r[key] for r in rows if r['dataset']==ds and r['target']==t and r['protocol']=='strict' and r['method']==method and r['seed']==seed)
                          for method in [MIXED,MAIN] for seed in [11,22,33]] for ds,t in TASKS])
        matrices[key]=matrix.tolist();im=ax.pcolormesh(matrix,cmap='viridis',rasterized=False);ax.invert_yaxis()
        ax.set(xticks=np.arange(6)+.5,xticklabels=['M11','M22','M33','F11','F22','F33'],yticks=np.arange(6)+.5,yticklabels=['Cranfield','ESPset','Cooler','Valve','Pump','Accumulator'],title=title)
        fig.colorbar(im,ax=ax,shrink=.7)
    fig.savefig(out/'Fig6_representation_diagnostics.pdf');plt.close(fig)
    write(out/'Fig6_values.json',matrices)

def record_vectors(z,y,parents,ids):
    if parents is not None:
        z=np.stack([z[parents==i].mean(0) for i in ids]);y=np.array([y[np.flatnonzero(parents==i)[0]] for i in ids])
    return z/np.linalg.norm(z,axis=1,keepdims=True).clip(1e-12),y

def geom_metrics(z,y):
    z=np.asarray(z,dtype=np.float64);g=np.clip(z@z.T,-1,1);dist=np.maximum(0,2-2*g)
    alignment=[]
    for k in np.unique(y):
        ix=np.where(y==k)[0]
        if len(ix)>1:alignment.append(float(dist[np.ix_(ix,ix)].sum()/(len(ix)*(len(ix)-1))))
    labels=(y[:,None]==y[None,:]).astype(float)
    center=lambda a:a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean()
    cg,cl=center(g),center(labels)
    cka=float((cg*cl).sum()/np.sqrt((cg*cg).sum()*(cl*cl).sum()).clip(1e-15))
    return {'linear_label_CKA':cka,'class_balanced_positive_alignment_squared_distance':float(np.mean(alignment))}

def reconstruct_analyses(runs,assets,out,a):
    import torch
    from reproduce import load_model,prepared_path
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=[];reference=read(assets/'analyses/loss_representation_analysis.json')['runs']
    for r in runs:
        if r['method'] not in [MAIN,MIXED]:continue
        model,icon,_=load_model(r,assets,a.device)
        views={}
        with np.load(prepared_path(r,assets),allow_pickle=False) as data:
            for split in ['val','test']:
                X=data[split+'_X'];features=[]
                with torch.inference_mode():
                    for i in range(0,len(X),a.batch):
                        h=model.features(torch.from_numpy(X[i:i+a.batch]).to(a.device));features.append(icon.encode_signal(h).cpu().numpy())
                z=np.concatenate(features);parents=data[split+'_parent_record'] if split+'_parent_record' in data else None
                views[split]=record_vectors(z,data[split+'_y'],parents,data[split+'_indices'])
        z,y=views['test'];v,vy=views['val'];stats=geom_metrics(z,y)
        gaps=[float(np.square(z[y==k].mean(0)-v[vy==k].mean(0)).sum()) for k in np.unique(y)]
        stats['class_balanced_source_val_to_test_centroid_gap']=float(np.mean(gaps))
        old=next(x for x in reference if all(x[k]==r[k] for k in ['dataset','target','method','protocol','seed']))
        error=max(abs(stats[k]-old[k]) for k in stats)
        if error>2e-5:raise ValueError(f"Representation metric mismatch: {r['id']}, error {error}")
        row={**{k:r[k] for k in ['dataset','target','method','protocol','seed']},**stats,'max_absolute_difference_from_recorded_analysis':error}
        rows.append(row);print(r['id'],error,flush=True)
        del model,icon
        if a.device=='cuda':torch.cuda.empty_cache()
    if not rows:raise ValueError('Select the full or mixed L1 objective')
    write(out/'reconstructed_representation_analyses.json',rows)

def latency(runs,assets,out,a):
    import torch
    from reproduce import load_model,prepared_path
    if a.device!='cuda' or not torch.cuda.is_available():raise RuntimeError('A CUDA GPU is required for latency measurements')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    report=[]
    for ds in ['Cranfield','ESPset','ZeMA']:
        chosen=[r for r in runs if r['dataset']==ds and r['method']==MAIN and r['protocol']=='strict' and r['seed']==11]
        if not chosen:continue
        models=[];inputs=[];id_sets=[]
        for r in chosen:
            models.append(load_model(r,assets,'cuda'))
            with np.load(prepared_path(r,assets),allow_pickle=False) as z:
                x=z['test_X'];ids=z['test_indices']
                if ds=='Cranfield':
                    parents=z['test_parent_record'];x=np.stack([x[parents==k] for k in ids])
                else:x=x[:,None,:,:]
                inputs.append(x);id_sets.append(ids)
        common=sorted(set(id_sets[0].tolist()).intersection(*(set(x.tolist()) for x in id_sets[1:])))[:128]
        host=torch.from_numpy(np.stack([x[[{int(k):i for i,k in enumerate(ids)}[int(k)] for k in common]] for x,ids in zip(inputs,id_sets)],axis=1)).pin_memory()
        def forward(batch):
            outputs=[]
            for i,(model,icon,proto) in enumerate(models):
                x=batch[:,i];n,s,l,c=x.shape
                z=icon.encode_signal(model.features(x.reshape(n*s,l,c)))
                p=torch.softmax(z@proto.T/.07,dim=-1).reshape(n,s,-1).mean(1)
                outputs.append(p.argmax(-1))
            return torch.stack(outputs,dim=1)
        for batch_size in [1,32]:
            batches=[host[i:i+batch_size] for i in range(0,128,batch_size) if len(host[i:i+batch_size])==batch_size][:4]
            timings=[]
            with torch.inference_mode():
                for i in range(100):forward(batches[i%len(batches)].cuda(non_blocking=True))
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                for rnd in range(5):
                    for i in range(100):
                        torch.cuda.synchronize();start=time.perf_counter()
                        forward(batches[i%len(batches)].cuda(non_blocking=True)).cpu();torch.cuda.synchronize()
                        timings.append((time.perf_counter()-start)*1000)
            rounds=np.asarray(timings).reshape(5,100).mean(1)
            report.append({'dataset':ds,'batch_records':batch_size,'rounds':5,'calls_per_round':100,'latency_mean_ms':float(rounds.mean()),'latency_sample_sd_ms':float(rounds.std(ddof=1)),
                           'latency_P95_ms':float(np.percentile(timings,95)),'throughput_records_s':float(batch_size*1000/np.mean(timings)),
                           'peak_allocated_MB':torch.cuda.max_memory_allocated()/1e6,'GPU':torch.cuda.get_device_name(0),'individual_call_ms':timings})
            print(ds,batch_size,rounds.mean(),flush=True)
        models.clear();del host;torch.cuda.empty_cache()
    if not report:raise ValueError('Latency mode requires main-method strict seed11 runs.')
    write(out/'new_latency_measurements.json',report)
