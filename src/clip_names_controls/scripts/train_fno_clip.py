"""FNO + Qwen + multi-positive I-Con, CLIP cosine-prototype CLASSIFICATION.

NO class-head CE; class-head parameters excluded from optimizer and never used
for validation/test/inference. One real batch32 (last batch possibly smaller).
Validate and select on train-known candidate bank; test once after best restore.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from fno_semantic.original_fno import MainFNO
from fno_semantic.clip_similarity import CLIPICon
from fno_semantic.cache_io import read_cache,resolve_knowledge_tier
from fno_semantic.data_io import read_prepared,digest
from scripts.train_fno_semantic import write_json,seed_all,metric,atomic_checkpoint


def signature(args,meta):
    root=Path(__file__).resolve().parents[1]
    names=['fno_semantic/original_fno.py','fno_semantic/clip_similarity.py',
           'fno_semantic/semantic.py','fno_semantic/cache_io.py',
           'fno_semantic/data_io.py','fno_semantic/texts.py',
           'scripts/train_fno_clip.py','scripts/train_fno_semantic.py']
    h=hashlib.sha256()
    for name in names:
        h.update(name.encode());h.update((root/name).read_bytes())
    return {'experiment':'clip_similarity_multipos_icon','inference':'cosine_to_frozen_text_prototypes',
            'dataset':meta['dataset'],'target':meta['target'],'protocol':meta['protocol'],
            'seed':int(meta['seed']),'prepared_sha256':digest(args.prepared),
            'cache_sha256':digest(args.cache),'code_sha256':h.hexdigest(),
            'objective':args.objective,'temperature':args.temperature,'icon_alpha':args.icon_alpha,
            'batch':args.batch,'epochs':args.epochs,'patience':args.patience,'lr':args.lr,
            'init_checkpoint_sha256':digest(args.init_checkpoint) if args.init_checkpoint else None}


def evaluate_clip(fno,icon,view,device,text_vectors,class_ids,classes,
                  temperature=0.07,bs=8):
    fno.eval();icon.eval();probs=[];raws=[]
    with torch.no_grad():
        for start in range(0,len(view['y']),bs):
            X=torch.from_numpy(view['X'][start:start+bs]).to(device)
            cos=icon.cosine_logits(fno.features(X),text_vectors,class_ids,
                                   n_classes=classes,temperature=1.0)
            raw=cos.cpu().numpy();raws.append(raw)
            probs.append(torch.softmax(cos/temperature,dim=-1).cpu().numpy())
    p=np.concatenate(probs);raw=np.concatenate(raws)
    out,pred=metric(view['y'],p,classes,view.get('parent_record'))
    if pred['indices'] is None:pred['indices']=view['indices']
    # The official Cranfield decision first averages softmax over 5 cycles.
    # raw_cosine remains per cycle; not required to compute official F1.
    pred['raw_cosine_per_cycle']=raw
    return out,pred


def run(args):
    if args.batch<1 or args.lr<=0 or args.epochs<1 or args.patience<1:
        raise ValueError('bad optimizer/training settings')
    if not 0<=args.icon_alpha<1 or not 0<args.temperature<=1:
        raise ValueError('invalid I-Con alpha/tau')
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, unavailable')
    device=torch.device(args.device)
    d,meta=read_prepared(args.prepared)
    seed_all(int(meta['seed']))
    classes=int(meta['classes'])
    vec,ids,cache_meta,_=read_cache(args.cache,meta['dataset'],meta['target'],classes,
                                   allow_mock=args.qa_synthetic)
    # I-Con uniformly weights EACH text candidate; use equal K per class.
    counts=np.bincount(ids,minlength=classes)
    if np.any(counts<=0) or len(set(counts.tolist()))!=1:
        raise ValueError('training requires equal number of verified descriptions per class')
    vectors=torch.from_numpy(vec).to(device)
    class_ids=torch.from_numpy(ids).to(device)
    tier=resolve_knowledge_tier(cache_meta,meta['dataset'],meta['target'])
    spec=signature(args,meta)
    spec['knowledge_tier']=tier
    out=Path(args.out)
    if args.qa_synthetic:out=out/'_QA_NEVER_REPORT'
    out.mkdir(parents=True,exist_ok=True)
    signature_path=out/'signature.json'
    if signature_path.exists():
        if json.loads(signature_path.read_text('utf-8'))!=spec:
            raise RuntimeError('output directory signature mismatch')
        if not args.resume:raise RuntimeError('existing output, use --resume')
    else:
        if any(out.iterdir()):raise RuntimeError('output not empty')
        write_json(signature_path,spec)
    fno=MainFNO(meta['dataset'],d['train']['X'].shape[-1],classes).to(device)
    if args.init_checkpoint:
        obj=torch.load(args.init_checkpoint,map_location='cpu',weights_only=False)
        fno.load_state_dict(obj['model'] if isinstance(obj,dict) and 'model' in obj else obj,strict=True)
    icon=CLIPICon(1536,vectors.shape[1]).to(device)
    # The original FNO C-way classification head exists for checkpoint key
    # compatibility ONLY. It receives no gradient and is never evaluated.
    trainable=list(fno.original.backbone.parameters())+list(icon.parameters())
    opt=torch.optim.AdamW(trainable,lr=args.lr,weight_decay=1e-4)
    best=-1.;bad=0;best_epoch=0;start_epoch=1
    rng=np.random.RandomState(int(meta['seed']))
    if args.resume and (out/'result.json').exists():
        print('Already complete:',out);return
    if args.resume:
        if not (out/'last.pt').exists() or not (out/'best.pt').exists():
            raise RuntimeError('resume checkpoints missing')
        st=torch.load(out/'last.pt',map_location=device,weights_only=False)
        if st['signature']!=spec:raise RuntimeError('resume mismatched signature')
        fno.load_state_dict(st['model']);icon.load_state_dict(st['icon'])
        opt.load_state_dict(st['optimizer']);start_epoch=st['epoch']+1
        best=st['best'];bad=st['bad'];best_epoch=st['best_epoch'];rng.set_state(st['np_rng'])
        torch.set_rng_state(st['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(st['cuda_rng'])
    tic=time.perf_counter()
    for epoch in range(start_epoch,args.epochs+1):
        if bad>=args.patience:break
        fno.train();icon.train()
        order=rng.permutation(len(d['train']['y']))
        if args.qa_synthetic:order=order[:min(args.batch,len(order))]
        total=0.;n_anchor=0;peer_anchor=0
        for st in range(0,len(order),args.batch):
            ix=order[st:st+args.batch]
            x=torch.from_numpy(d['train']['X'][ix]).to(device)
            y=torch.from_numpy(d['train']['y'][ix]).to(device)
            opt.zero_grad(set_to_none=True)
            h=fno.features(x)
            loss=icon(h,y,vectors,class_ids,temperature=args.temperature,
                      alpha=args.icon_alpha,objective=args.objective)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite I-Con')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())*len(ix)
            peer_anchor+=int(((y[:,None]==y[None,:])&~torch.eye(len(y),device=device,dtype=torch.bool)).any(1).sum())
            n_anchor+=len(ix)
        validation,_=evaluate_clip(fno,icon,d['val'],device,vectors,class_ids,
                                  classes,args.temperature,args.eval_batch)
        f1=validation['macro_f1']
        if f1>best+1e-12:
            best=f1;bad=0;best_epoch=epoch
            atomic_checkpoint({'model':fno.state_dict(),'icon':icon.state_dict(),
                'epoch':epoch,'val_macro_f1':f1,'signature':spec,
                'text_model':cache_meta['model'],'embedding_dim':vectors.shape[1],
                'dataset':meta['dataset'],'target':meta['target'],'class_names':meta['class_names'],
                'text_base_url':cache_meta.get('base_url'),
                'preprocessing_fingerprint':hashlib.sha256(json.dumps(meta.get('normalizer'),sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest(),
                'inference':'clip_similarity'},out/'best.pt')
        else:bad+=1
        with (out/'history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'epoch':epoch,'val_macro_f1':f1,'best_val':best,
                'best_epoch':best_epoch,'bad_epochs':bad,'train_icon':total/len(order),
                'peer_positive_anchor_fraction':peer_anchor/max(n_anchor,1),
                'batch':args.batch,'no_gradient_accumulation':True,
                'elapsed_seconds':time.perf_counter()-tic},ensure_ascii=False)+'\n')
        atomic_checkpoint({'model':fno.state_dict(),'icon':icon.state_dict(),
            'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'bad':bad,
            'best_epoch':best_epoch,'signature':spec,'np_rng':rng.get_state(),
            'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None},out/'last.pt')
        print(f'epoch={epoch} ICon={total/len(order):.5f} valF1={f1:.5f} best={best:.5f}@{best_epoch}',flush=True)
        if bad>=args.patience:break
    if not (out/'best.pt').exists():raise RuntimeError('no selected best checkpoint')
    state=torch.load(out/'best.pt',map_location=device,weights_only=False)
    fno.load_state_dict(state['model']);icon.load_state_dict(state['icon'])
    validation,val_pred=evaluate_clip(fno,icon,d['val'],device,vectors,class_ids,
                                      classes,args.temperature,args.eval_batch)
    testing,test_pred=evaluate_clip(fno,icon,d['test'],device,vectors,class_ids,
                                   classes,args.temperature,args.eval_batch)
    for name,pred in [('val',val_pred),('test',test_pred)]:
        np.savez_compressed(out/(name+'_predictions.npz'),**pred)
    write_json(out/'result.json',{'dataset':meta['dataset'],'target':meta['target'],
        'seed':int(meta['seed']),'protocol':meta['protocol'],
        'approach':'clip_similarity_no_classification_ce',
        'objective':args.objective,'train_loss':'multi_positive_icon_only',
        'inference':'cosine_fno_to_text_prototypes','text_model':cache_meta['model'],
        'text_mode':cache_meta['mode'],'knowledge_tier':tier,'embedding_dim':vectors.shape[1],
        'validation':validation,'test':testing,'best_epoch':best_epoch,
        'alpha':args.icon_alpha,'temperature':args.temperature,'batch':args.batch,
        'qa_synthetic':args.qa_synthetic,'elapsed_seconds':time.perf_counter()-tic})
    print('TEST',testing['macro_f1'],'saved',out)


def parser():
    p=argparse.ArgumentParser(description='CLIP-style FNO classification with Qwen frozen text prototypes')
    p.add_argument('--prepared',required=True)
    p.add_argument('--cache',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--objective',choices=['symmetric','mixed'],default='symmetric',
                   help='symmetric adds text->signal I-Con to v1.3 mixed signal-anchor loss')
    p.add_argument('--temperature',type=float,default=.07)
    p.add_argument('--icon-alpha',type=float,default=.2)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--eval-batch',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--init-checkpoint',default=None)
    p.add_argument('--qa-synthetic',action='store_true')
    p.add_argument('--resume',action='store_true')
    return p

if __name__=='__main__':run(parser().parse_args())
