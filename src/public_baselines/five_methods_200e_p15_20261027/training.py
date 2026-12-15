import math,time,json,copy,gc
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import ROOT,dump,seed_all,classification_metric,complete_classification
from paper_models import HAMCP,SiameseEncoder,MantisClassifier

def history(out,row):
    with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    dump(out/'progress.json',row)

def predict(model,x,batch=64):
    model.eval();ans=[]
    with torch.no_grad():
        for a in range(0,len(x),batch):
            z=model(torch.as_tensor(x[a:a+batch],device='cuda',dtype=torch.float32))
            if isinstance(z,tuple):z=z[0]
            ans.append(z.softmax(-1).cpu().numpy())
    return np.concatenate(ans)

def fit_supervised(task,out,d,model,small=False,batch=64,lr=.001,wd=0,aux=False,opt=None):
    model.cuda();params=[p for p in model.parameters() if p.requires_grad]
    opt=opt or torch.optim.AdamW(params,lr=lr,weight_decay=wd)
    epochs=1 if small else 200;best=-1.;bad=0;actual=0
    trainx=d['train']['X'];trainy=d['train']['y'];best_epoch=0
    initial_frozen={n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad and n.startswith('backbone.')}
    for epoch in range(epochs):
        start=time.time();model.train();loss_sum=0.;seen=0
        order=np.random.permutation(len(trainy))
        if small:order=order[:batch*2]
        # Avoid single-case batches for BN heads. No sample is removed in normal training.
        chunks=list(np.array_split(order,max(1,math.ceil(len(order)/batch))))
        if len(chunks)>1 and len(chunks[-1])==1:chunks[-2]=np.r_[chunks[-2],chunks.pop()]
        for idx in chunks:
            x=torch.as_tensor(trainx[idx],device='cuda',dtype=torch.float32);y=torch.tensor(trainy[idx],device='cuda')
            opt.zero_grad(set_to_none=True);z=model(x)
            if aux:logits,recon=z;loss=F.cross_entropy(logits,y)+(recon-x).square().mean()
            else:loss=F.cross_entropy(z,y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            if hasattr(model,'backbone') and not model.frozen and epoch==0 and seen==0:
                used=[(n,p) for n,p in model.backbone.named_parameters() if p.requires_grad]
                missing=[n for n,p in used if p.grad is None]
                assert not missing, f'FullFT trainable backbone tensors without gradients: {missing}'
                assert all(torch.isfinite(p.grad).all() for _,p in used)
                changed_before={n:p.detach().clone() for n,p in used}
                opt.step()
                changed=[n for n,p in used if not torch.equal(p.detach(),changed_before[n])]
                assert changed,'FullFT backbone received no parameter update'
                dump(out/'full_finetune_gradient_audit.json',{'all_trainable_backbone_tensors_receive_finite_gradients':True,'backbone_tensors_updated_first_step':changed,'unused_projection_excluded':True})
                del changed_before
            else:opt.step()
            loss_sum+=float(loss.detach())*len(idx);seen+=len(idx)
        probability=predict(model,d['val']['X'],batch)
        metric,_=classification_metric(d['val'],probability,np.arange(task['classes']))
        score=metric['macro_f1'];actual=epoch+1
        if score>best+1e-12:best=score;best_epoch=actual;bad=0;torch.save(model.state_dict(),out/'best.pt')
        else:bad+=1
        history(out,{'epoch':actual,'max_epochs':epochs,'patience':15,'bad_epochs':bad,'loss':loss_sum/seen,'val_macro_f1':score,'epoch_seconds':time.time()-start})
        state={'epoch':actual,'model':model.state_dict(),'optimizer':opt.state_dict(),'best_val_macro_f1':best,'bad_epochs':bad}
        torch.save(state,out/'last_state.pt.tmp');(out/'last_state.pt.tmp').replace(out/'last_state.pt')
        if bad>=15:break
    for n,p in model.named_parameters():
        if n in initial_frozen and not torch.equal(p.detach().cpu(),initial_frozen[n]):raise ValueError('Frozen backbone changed')
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cuda'))
    complete_classification(task,out,d,{p:predict(model,d[p]['X'],batch) for p in ['val','test']},np.arange(task['classes']),extra={'max_epochs':epochs,'epochs_run':actual,'patience':15,'best_epoch':best_epoch,'selection':'fixed source validation macro-F1','restore_best':True,'frozen_backbone_exactly_unchanged':bool(initial_frozen)})

def load_mantis(task,d):
    import sys,hashlib
    sys.path.insert(0,str(ROOT/'mantis_source/src'))
    from mantis.architecture import MantisV2
    from safetensors.torch import load_file
    path=ROOT/'checkpoints/MantisV2';lock=json.loads((path/'WEIGHT_LOCK.json').read_text())
    for name,meta in lock['files'].items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Mantis checkpoint changed')
    cfg=json.loads((path/'config.json').read_text());cfg['device']='cpu';cfg['pre_training']=False;cfg['return_transf_layer']=-1;cfg['output_token']='cls_token'
    backbone=MantisV2(**cfg);backbone.load_state_dict(load_file(str(path/'model.safetensors')),strict=True)
    return MantisClassifier(backbone,d['train']['X'].shape[-1],task['classes'],task['method']=='MantisHead')

def run_mantis(task,out,d,small=False):
    model=load_mantis(task,d).cuda();frozen=task['method']=='MantisHead'
    dump(out/'model_meta.json',{'weight_lock':json.loads((ROOT/'checkpoints/MantisV2/WEIGHT_LOCK.json').read_text()),'variant':'head_only' if frozen else 'full_finetune','classification_head':'BatchNorm + Linear, same architecture for both variants','token_policy':'all six pretrained transformer blocks, final CLS for both variants','input_adapter':'linear interpolation to512; channels encoded separately, concatenated','trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'unused_pretraining_projection':'prj is not part of downstream classifier and is excluded from optimizer'})
    # Cache deterministic frozen backbone features; train head through the same supervised loop.
    if frozen:
        before={n:p.detach().cpu().clone() for n,p in model.backbone.named_parameters()}
        model.eval();emb={}
        with torch.no_grad():
            for p,v in d.items():
                parts=[]
                for i in range(0,len(v['X']),16):parts.append(model.encode(torch.tensor(v['X'][i:i+16],device='cuda')).cpu().numpy())
                emb[p]=dict(v,X=np.concatenate(parts))
        torch.save(model.backbone.state_dict(),out/'frozen_backbone.pt')
        fit_supervised(task,out,emb,model.head,small,batch=64,lr=2e-4,wd=.05)
        assert all(torch.equal(p.detach().cpu(),before[n]) for n,p in model.backbone.named_parameters())
        result=json.loads((out/'result.json').read_text());result['extra']['frozen_backbone_exactly_unchanged']=True;dump(out/'result.json',result)
    else:fit_supervised(task,out,d,model,small,batch=8 if task['dataset']=='ZeMA' else 32,lr=2e-4,wd=.05)

def encode(net,x,batch=128):
    net.eval();ans=[]
    with torch.no_grad():
        for a in range(0,len(x),batch):ans.append(net(torch.tensor(x[a:a+batch],device='cuda',dtype=torch.float32)).cpu().numpy())
    return np.concatenate(ans)

def knn_scores(train,labels,x,classes):
    from sklearn.metrics import pairwise_distances
    scores=[]
    for k in range(classes):
        dist=pairwise_distances(x,train[labels==k]);nearest=min(3,dist.shape[1]);scores.append(-np.partition(dist,nearest-1,axis=1)[:,:nearest].mean(1))
    s=np.stack(scores,1);e=np.exp(s-s.max(1,keepdims=True));return e/e.sum(1,keepdims=True)

def run_siamese(task,out,d,small=False):
    from sklearn.preprocessing import RobustScaler
    import joblib
    scaler=RobustScaler().fit(d['train']['X']);d={p:dict(v,X=scaler.transform(v['X']).astype(np.float32)) for p,v in d.items()}
    net=SiameseEncoder().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
    y=d['train']['y'];by=[np.flatnonzero(y==k) for k in range(task['classes'])];best=-1.;bad=0
    for ep in range(1 if small else 200):
        start=time.time();net.train();pairs=[]
        for k,ix in enumerate(by):
            for j in range(20 if small else 500):
                same=j%2==0;a=int(np.random.choice(ix));other=k if same else int(np.random.choice([c for c in range(len(by)) if c!=k]));b=int(np.random.choice(by[other]));pairs.append((a,b,float(same)))
        np.random.shuffle(pairs);losses=[]
        for a in range(0,len(pairs),128):
            part=np.array(pairs[a:a+128]);x1=torch.tensor(d['train']['X'][part[:,0].astype(int)],device='cuda');x2=torch.tensor(d['train']['X'][part[:,1].astype(int)],device='cuda');same=torch.tensor(part[:,2],device='cuda',dtype=torch.float32)
            opt.zero_grad();dist=(net(x1)-net(x2)).norm(dim=-1);loss=(same*dist.square()+(1-same)*(1-dist).clamp_min(0).square()).mean();loss.backward();opt.step();losses.append(float(loss.detach()))
        tr=encode(net,d['train']['X']);va=encode(net,d['val']['X']);score,_=classification_metric(d['val'],knn_scores(tr,y,va,task['classes']),np.arange(task['classes']))
        s=score['macro_f1']
        if s>best+1e-12:best=s;bad=0;torch.save(net.state_dict(),out/'best.pt')
        else:bad+=1
        history(out,{'epoch':ep+1,'max_epochs':200,'patience':15,'bad_epochs':bad,'val_macro_f1':s,'loss':np.mean(losses),'epoch_seconds':time.time()-start})
        if bad>=15:break
    net.load_state_dict(torch.load(out/'best.pt',weights_only=True));tr=encode(net,d['train']['X']);joblib.dump(scaler,out/'scaler.joblib');np.savez_compressed(out/'knn_reference.npz',embeddings=tr,labels=y)
    complete_classification(task,out,d,{p:knn_scores(tr,y,encode(net,d[p]['X']),task['classes']) for p in ['val','test']},np.arange(task['classes']),extra={'independent_reproduction':True,'max_epochs':200,'patience':15,'epochs_run':ep+1,'classes_metric':'all five fixed classes, not dynamic macro-F1','pairs_per_class':500,'pair_balance':'250 positive +250 negative; paper numerical ambiguity disclosed','knn_k_per_class':3})

class FrozenHAMCPHead(nn.Module):
    def __init__(self,encoder,k):
        super().__init__();self.encoder=encoder;self.head=nn.Linear(encoder.norm.normalized_shape[0],k)
        for p in encoder.parameters():p.requires_grad=False
    def train(self,mode=True):super().train(mode);self.encoder.eval();return self
    def forward(self,x):
        with torch.no_grad():z=self.encoder(x)[0]
        return self.head(z)

def run_hamcp(task,out,d,small=False):
    model=HAMCP(d['train']['X'].shape[1],small).cuda();opt=torch.optim.AdamW(model.student.parameters(),lr=.001,weight_decay=.05)
    best=float('inf');bad=0;maxep=1 if small else 200;batch=2 if small else 8
    for ep in range(maxep):
        start=time.time();model.student.train();order=np.random.permutation(len(d['train']['X']));losses=[]
        if small:order=order[:4]
        # Source batch256 via 32 microbatches. Small final logical batch is averaged by actual count.
        for base in range(0,len(order),256):
            chunk=order[base:base+256];opt.zero_grad(set_to_none=True);centers=[]
            for a in range(0,len(chunk),batch):
                ix=chunk[a:a+batch];x=torch.tensor(d['train']['X'][ix],device='cuda');loss,center=model.objective(x,small)
                if not torch.isfinite(loss):raise ValueError('Nonfinite HAMCP')
                (loss*len(ix)/len(chunk)).backward();centers.append((center,len(ix)));losses.append(float(loss.detach()))
            opt.step();m=.9995-(.9995-.996)*(1+math.cos(math.pi*ep/maxep))/2
            model.update_teacher(m,sum(c*n for c,n in centers)/len(chunk))
        # Fixed source validation subset, fixed augmentation RNG each epoch; no test access.
        model.student.eval();model.teacher.eval()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(task['seed']+90001);torch.cuda.manual_seed_all(task['seed']+90001)
            vals=[]
            with torch.no_grad():
                for a in range(0,min(len(d['val']['X']),32),batch):vals.append(float(model.objective(torch.tensor(d['val']['X'][a:a+batch],device='cuda'),small)[0]))
        v=float(np.mean(vals))
        if v<best-1e-8:best=v;bad=0;torch.save(model.student.state_dict(),out/'ssl_best.pt')
        else:bad+=1
        history(out,{'stage':'pretrain','epoch':ep+1,'max_epochs':maxep,'patience':15,'bad_epochs':bad,'loss':np.mean(losses),'val_ssl_loss':v,'epoch_seconds':time.time()-start})
        opt.param_groups[0]['lr']=.001*(1+math.cos(math.pi*(ep+1)/maxep))/2
        if bad>=15:break
    model.student.load_state_dict(torch.load(out/'ssl_best.pt',weights_only=True));encoder=model.student
    del opt;del model;gc.collect();torch.cuda.empty_cache()
    headout=out/'linear_probe';headout.mkdir(exist_ok=True)
    # Deterministic frozen embeddings remove redundant backbone passes while training the linear head.
    encoder.eval();emb={}
    with torch.no_grad():
        for p,v in d.items():
            z=[]
            for a in range(0,len(v['X']),16):z.append(encoder(torch.tensor(v['X'][a:a+16],device='cuda'))[0].cpu().numpy())
            emb[p]=dict(v,X=np.concatenate(z))
    linear=nn.Linear(encoder.norm.normalized_shape[0],task['classes']).cuda()
    fit_supervised(task,headout,emb,linear,small,64,.001)
    result=json.loads((headout/'result.json').read_text());result['extra'].update(ssl_epochs_run=ep+1,ssl_max_epochs=200,independent_paper_reproduction=True,assumptions='REPRODUCTION_NOTES.md');dump(out/'result.json',result)
    for p in ['val','test']:
        import shutil;shutil.copyfile(headout/f'{p}_predictions.npz',out/f'{p}_predictions.npz')
