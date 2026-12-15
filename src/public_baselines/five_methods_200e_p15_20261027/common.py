import os,sys,json,hashlib,time,random
from pathlib import Path
import numpy as np

ROOT=Path(os.environ.get('BASELINE_ROOT',Path(__file__).resolve().parent)).resolve()
sys.path[:0]=[str(ROOT/'recipes'),str(ROOT/'review')]
PROTOCOL=ROOT/'protocol'
SOURCES={'clean_root':str(ROOT/'clean'),
         'espset_zip':os.environ.get('SPFNO_ESPSET_ZIP','')}

def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf8');tmp.replace(path)

def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')))
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def source_digest():
    h=hashlib.sha256()
    for p in sorted(Path(os.environ.get('SPFNO_BASELINE_SOURCE',str(Path(__file__).parent))).glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def classification_views(task):
    from preprocessing import load_recipe_view,TrainChannelScale
    d={p:load_recipe_view(task['dataset'],task['method'],task['protocol'],task['seed'],p,
                         protocol_root=PROTOCOL,**SOURCES) for p in ['train','val','test']}
    required=d['train'].get('required_fit_transform','')
    scale=None
    if 'channel_max' in required or 'channel StandardScaler' in required:
        scale=TrainChannelScale('channel_max' if 'channel_max' in required else 'standard')
        scale.fit(d['train']['X'],partition='train')
        for v in d.values():v['X']=scale.transform(v['X'])
    for p,v in d.items():
        v['X']=np.ascontiguousarray(v['X'],dtype=np.float32)
        if not np.isfinite(v['X']).all():raise ValueError(f'Nonfinite {p} features')
        if task['dataset']=='ZeMA':v['y']=v['y'][:,task['target_index']]
        v['y']=v['y'].astype(np.int64)
        if set(np.unique(v['y']))!=set(range(task['classes'])):raise ValueError(f'Incomplete classes in {p}')
    return d,None if scale is None else scale.state()


def grouped(v,scores,classes,prob=True):
    if 'parent_record' not in v:return v['y'],scores,v['indices']
    from adapters import aggregate_record_probabilities,aggregate_record_scores
    fn=aggregate_record_probabilities if prob else aggregate_record_scores
    ids,s=fn(scores,v['parent_record'],classes,list(range(len(classes))))
    labels=np.array([v['y'][np.flatnonzero(v['parent_record']==i)[0]] for i in ids])
    return labels,s,ids

def classification_metric(v,scores,classes,prob=True):
    from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,confusion_matrix
    y,s,ids=grouped(v,scores,classes,prob)
    pred=s.argmax(1)
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'confusion_matrix':confusion_matrix(y,pred,labels=classes).tolist(),'n':len(y)},(y,s,ids)

def complete_classification(task,out,d,pred,classes,prob=True,extra=None):
    metrics={}
    for p in ['val','test']:
        metrics[p],(y,s,ids)=classification_metric(d[p],pred[p],classes,prob)
        np.savez_compressed(out/f'{p}_predictions.npz',y=y,scores=s,indices=ids,classes=classes)
    dump(out/'result.json',{'task':task,'status':'complete','metrics':metrics,'extra':extra or {},
         'source_digest':source_digest(),'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})

