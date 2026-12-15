"""Original FNO + frozen Qwen + Multi-Positive I-Con or prototype baseline.

- ONE real physical batch of 32; no microbatch or gradient accumulation;
- Multi-positive I-Con candidates: other samples in batch + Qwen texts;
- Validation only for best selection; test exactly once after restored best;
- Cranfield: aggregate probabilities for all five cycles per parent before F1.
"""
import os,sys,json,math,time,random,argparse,hashlib
# cuBLAS workspace must be configured before CUDA/PyTorch initialization.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from fno_semantic.original_fno import MainFNO
from fno_semantic.semantic import SemanticHead, MultiPositiveICon
from fno_semantic.data_io import read_prepared,digest
from fno_semantic.cache_io import read_cache


def write_json(path,data):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    tmp.replace(p)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')))
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def effective_weights(y,classes,device):
    cnt=np.bincount(y,minlength=classes).astype(np.float64)
    if np.any(cnt<=0):raise ValueError('missing train class')
    beta=.999;eff=-np.expm1(cnt*np.log(beta))/(1-beta)
    w=np.minimum((eff.max()/eff)**.5,6.)
    return torch.as_tensor(w,dtype=torch.float32,device=device)

def metric(yt,prob,classes,parent=None):
    if parent is not None:
        uu,inv=np.unique(parent,return_inverse=True)
        probs=np.zeros((len(uu),classes),dtype=np.float64)
        np.add.at(probs,inv,prob)
        counts=np.bincount(inv)
        probs/=counts[:,None]
        yy=np.zeros(len(uu),dtype=np.int64)
        for j in range(len(uu)):
            labels=np.unique(yt[inv==j]);assert len(labels)==1
            yy[j]=labels[0]
        yt=yy;prob=probs
        ids=uu
    else:ids=None
    pred=prob.argmax(1)
    return ({'n':len(yt),'accuracy':float(accuracy_score(yt,pred)),
             'macro_f1':float(f1_score(yt,pred,labels=np.arange(classes),average='macro',zero_division=0)),
             'confusion_matrix':confusion_matrix(yt,pred,labels=np.arange(classes)).tolist()},
            {'y':yt,'pred':pred,'scores':prob,'indices':ids})

def evaluate(model,view,device,classes,bs=8):
    model.eval();ans=[]
    with torch.no_grad():
        for st in range(0,len(view['y']),bs):
            x=torch.as_tensor(view['X'][st:st+bs],device=device)
            v=model(x).softmax(-1).cpu().numpy()
            ans.append(v)
    prob=np.concatenate(ans)
    if not np.isfinite(prob).all():raise RuntimeError('invalid eval probabilities')
    m,pred=metric(view['y'],prob,classes,view.get('parent_record'))
    if pred['indices'] is None:pred['indices']=view['indices']
    return m,pred

def atomic_checkpoint(obj,path):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    torch.save(obj,tmp);tmp.replace(path)

def make_signature(args,prepared_file,cache_file,meta,knowledge_tier=None):
    h=hashlib.sha256()
    # Bind experimental provenance to EVERY module affecting data validation,
    # text-cache interpretation, training, inference and metric computation.
    root=Path(__file__).resolve().parents[1]
    source_files=[root/'scripts/train_fno_semantic.py',
                  *(root/'fno_semantic'/name for name in
                    ('original_fno.py','semantic.py','cache_io.py','data_io.py','texts.py'))]
    for p in source_files:
        h.update(str(p.relative_to(root)).encode('utf-8'))
        h.update(p.read_bytes())
    return {'input_sha256':digest(prepared_file),'cache_sha256':digest(cache_file) if cache_file else None,
            'code_sha256':h.hexdigest(),'dataset':meta['dataset'],'target':meta['target'],
            'seed':meta['seed'],'protocol':meta['protocol'],'knowledge_tier':knowledge_tier,
            'semantic_weight':args.semantic_weight,'temperature':args.temperature,
            'icon_alpha':args.icon_alpha,'contrast_loss':args.contrast_loss,
            'learning_rate':args.lr,'batch':args.batch,'gradient_accumulation':False,
            'epochs':args.epochs,'patience':args.patience,
            'init_checkpoint_sha256':digest(args.init_checkpoint) if args.init_checkpoint else None}

def run(args):
    if args.semantic_weight<0 or args.batch<1:
        raise ValueError('invalid batch/semantic weight')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    device=torch.device(args.device)
    d,meta=read_prepared(args.prepared)
    dataset=meta['dataset'];target=meta['target'];classes=int(meta['classes']);seed=int(meta['seed'])
    seed_all(seed)
    if args.semantic_weight>0:
        if not args.cache:raise ValueError('semantic-weight>0 requires --cache')
        vec,ids,cache_meta,cache_sha=read_cache(args.cache,dataset,target,classes,allow_mock=args.qa_synthetic)
        texts=torch.from_numpy(vec).to(device)
        class_ids=torch.from_numpy(ids).to(device)
        if args.contrast_loss=='multipos_icon':
            # Every text is a separate candidate in the mixed softmax. Unequal
            # description counts would shift class prior and positive mass.
            per_class=np.bincount(ids,minlength=classes)
            if per_class.min()!=per_class.max():
                raise ValueError('MultiPositive I-Con requires equal numbers of text definitions per class; '
                                 'use one authoritative definition per class (or equal K per class)')
    else:
        texts=class_ids=None
    knowledge_tier=cache_meta.get('knowledge_tier') if texts is not None else None
    spec=make_signature(args,args.prepared,args.cache if args.semantic_weight>0 else None,meta,knowledge_tier)
    out=Path(args.out)
    if args.qa_synthetic:out=out/'_QA_NEVER_REPORT'
    out.mkdir(parents=True,exist_ok=True)
    conf=out/'signature.json'
    if conf.exists():
        if json.loads(conf.read_text(encoding='utf-8'))!=spec:raise RuntimeError('existing output has different signature')
        if not args.resume:raise RuntimeError('output exists. Use --resume or choose a new --out')
    else:
        if any(out.iterdir()):raise RuntimeError('nonempty output without signature')
        write_json(conf,spec)
    model=MainFNO(dataset,d['train']['X'].shape[-1],classes).to(device)
    if args.init_checkpoint:
        state=torch.load(args.init_checkpoint,map_location='cpu',weights_only=True)
        if isinstance(state,dict) and 'model' in state:state=state['model']
        model.load_state_dict(state,strict=True)
    aux=(MultiPositiveICon(1536,texts.shape[1]) if args.contrast_loss=='multipos_icon'
         else SemanticHead(1536,texts.shape[1])).to(device) if texts is not None else None
    parameters=list(model.parameters()) + (list(aux.parameters()) if aux else [])
    opt=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=.0001)
    weights=effective_weights(d['train']['y'],classes,device)
    best=-1.;bad=0;bestepoch=0;start=1
    rng=np.random.RandomState(seed)
    if args.resume and (out/'result.json').exists():
        print('COMPLETE run already evaluated; reusing',out);return
    if args.resume:
        if not (out/'last.pt').exists() or not (out/'best.pt').exists():raise RuntimeError('missing resumable checkpoints')
        state=torch.load(out/'last.pt',map_location=device,weights_only=False)
        if state['signature']!=spec:raise RuntimeError('resume signature differs')
        model.load_state_dict(state['model']);
        if aux is not None:aux.load_state_dict(state['aux'])
        opt.load_state_dict(state['optimizer'])
        start=state['epoch']+1;best=state['best'];bad=state['bad'];bestepoch=state['bestepoch']
        rng.set_state(state['np_rng']);torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
    tic=time.perf_counter()
    for epoch in (range(start,args.epochs+1) if bad<args.patience else ()):
        model.train()
        if aux:aux.train()
        order=rng.permutation(len(d['train']['y']))
        if args.qa_synthetic:order=order[:min(32,len(order))]
        total_ce=total_sem=0.
        contrast_anchors=contrast_with_peer_positive=0
        text_positive_mass_sum=negative_target_mass_sum=0.
        batch_sizes=[]
        for st in range(0,len(order),args.batch):
            # Full-graph contrastive batch, *not* 4 microbatches of 8.
            # The last incomplete batch is allowed; its true size is logged.
            ix=order[st:st+args.batch]
            batch_sizes.append(len(ix))
            x=torch.as_tensor(d['train']['X'][ix],device=device)
            y=torch.as_tensor(d['train']['y'][ix],device=device)
            opt.zero_grad(set_to_none=True)
            h=model.features(x)
            logits=model.logits_from_features(h)
            ce=F.cross_entropy(logits,y,weight=weights)
            loss=ce
            if aux is not None:
                if args.contrast_loss=='multipos_icon':
                    # Category equality is the ONLY positive-pair criterion.
                    # Same recording / same device / same operating condition / same
                    # parent / different domains are ALL permitted. Remove only
                    # the exact diagonal entry (the anchor compared with itself).
                    pair_pos=(y[:,None]==y[None,:])
                    pair_pos.fill_diagonal_(False)
                    contrast_anchors+=len(ix)
                    contrast_with_peer_positive+=int(pair_pos.any(dim=1).sum().item())
                    with torch.no_grad():
                        # Quantify how much target mass the current mixed-candidate
                        # I-Con actually assigns to correct Qwen texts.
                        ps=pair_pos.sum(1).float()
                        pt=(y[:,None]==class_ids[None,:]).sum(1).float()
                        ns=torch.full_like(ps,len(ix)-1)
                        K=ns+len(class_ids)
                        mt=(1.-args.icon_alpha)*pt/(ps+pt)+args.icon_alpha*pt/K
                        neg=args.icon_alpha*(K-ps-pt)/K
                        text_positive_mass_sum+=mt.sum().item()
                        negative_target_mass_sum+=neg.sum().item()
                    sem=aux(h,y,texts,class_ids,
                            temperature=args.temperature,alpha=args.icon_alpha)
                else:
                    semlogits=aux(h,texts,class_ids,temperature=args.temperature)
                    sem=F.cross_entropy(semlogits,y)
                loss=loss+args.semantic_weight*sem
                total_sem+=float(sem.detach())*len(ix)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            opt.step()
            total_ce+=float(ce.detach())*len(ix)
        val,_=evaluate(model,d['val'],device,classes,args.eval_batch)
        score=val['macro_f1']
        if score>best+1e-12:
            best=score;bestepoch=epoch;bad=0
            atomic_checkpoint({'model':model.state_dict(), 'aux':aux.state_dict() if aux else None,
                               'epoch':epoch,'val_macro_f1':score,'signature':spec},out/'best.pt')
        else:bad+=1
        row={'epoch':epoch,'best_epoch':bestepoch,'val_macro_f1':score,'best_val_macro_f1':best,
             'train_ce':total_ce/len(order),'train_semantic':total_sem/len(order),
             'train_nominal_batch':args.batch,'gradient_accumulation':False,
             'train_min_batch':min(batch_sizes),'train_max_batch':max(batch_sizes),
             'qwen_positive_target_mass':(text_positive_mass_sum/contrast_anchors
                                          if contrast_anchors else None),
             'negative_target_mass':(negative_target_mass_sum/contrast_anchors
                                     if contrast_anchors else None),
             'signal_positive_anchor_fraction':(contrast_with_peer_positive/contrast_anchors
                                                 if contrast_anchors else None),
             'bad_epochs':bad,'elapsed_seconds':time.perf_counter()-tic}
        with (out/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        atomic_checkpoint({'model':model.state_dict(),'aux':aux.state_dict() if aux else None,
                           'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'bad':bad,
                           'bestepoch':bestepoch,'signature':spec,'np_rng':rng.get_state(),
                           'torch_rng':torch.get_rng_state(),
                           'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None},out/'last.pt')
        print(f'epoch {epoch:03d} valF1={score:.5f} best={best:.5f}@{bestepoch} bad={bad}',flush=True)
        if bad>=args.patience:break
    if not (out/'best.pt').exists():raise RuntimeError('no best checkpoint')
    best_state=torch.load(out/'best.pt',map_location=device,weights_only=False)
    model.load_state_dict(best_state['model']);
    if aux:aux.load_state_dict(best_state['aux'])
    val,vpred=evaluate(model,d['val'],device,classes,args.eval_batch)
    # Test is evaluated here exactly once, after validation-based selection.
    test,tpred=evaluate(model,d['test'],device,classes,args.eval_batch)
    for p,pred in [('val',vpred),('test',tpred)]:
        np.savez_compressed(out/f'{p}_predictions.npz',**pred)
    result={'dataset':dataset,'target':target,'protocol':meta['protocol'],'seed':seed,'classes':classes,
            'validation':val,'test':test,'best_epoch':int(best_state['epoch']),
            'max_epochs':args.epochs,'patience':args.patience,
            'semantic_weight':args.semantic_weight,'temperature':args.temperature,
            'icon_alpha':args.icon_alpha,'contrast_loss':args.contrast_loss,
            'physical_batch':args.batch,'gradient_accumulation':False,
            'text_model':cache_meta['model'] if aux else None,
            'text_mode':cache_meta['mode'] if aux else None,
            'knowledge_tier':knowledge_tier,
            'train_class_counts':np.bincount(d['train']['y'],minlength=classes).tolist(),
            'class_weights':weights.cpu().numpy().tolist(),
            'test_used_for_selection':False,'qa_synthetic':args.qa_synthetic,
            'elapsed_seconds':time.perf_counter()-tic}
    write_json(out/'result.json',result)
    print('FINAL test_macro_f1',test['macro_f1'],'saved',out)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',required=True,help='original locked train/val/test arrays, npz')
    p.add_argument('--cache',help='frozen real Qwen text vector cache')
    p.add_argument('--out',required=True)
    p.add_argument('--semantic-weight',type=float,default=.2)
    p.add_argument('--temperature',type=float,default=.07)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--contrast-loss',choices=['multipos_icon','prototype'],default='multipos_icon')
    p.add_argument('--icon-alpha',type=float,default=0.2)
    p.add_argument('--eval-batch',type=int,default=8)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--init-checkpoint',help='Optional exact original FNO best.pt (not needed to train from scratch)')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--qa-synthetic',action='store_true',help='unit/integration tests only; never report scores')
    return p
if __name__=='__main__':run(parser().parse_args())
