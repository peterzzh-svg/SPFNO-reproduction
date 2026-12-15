from pathlib import Path
import os
import math, time, json

import numpy as np

import torch


from torch.nn import functional as F

from common import ROOT, dump, classification_metric, complete_classification

from paper_models import MantisClassifier



def history(out,row):

    with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

    dump(out/'progress.json',row)



def predict(model,x,batch=64):

    model.eval();ans=[]

    with torch.no_grad():

        for a in range(0,len(x),batch):

            z=model(torch.as_tensor(x[a:a+batch],device=os.environ.get('SPFNO_DEVICE','cuda'),dtype=torch.float32))

            if isinstance(z,tuple):z=z[0]

            ans.append(z.softmax(-1).cpu().numpy())

    return np.concatenate(ans)



def fit_supervised(task,out,d,model,small=False,batch=64,lr=.001,wd=0,aux=False,opt=None):

    model.to(os.environ.get('SPFNO_DEVICE','cuda'));params=[p for p in model.parameters() if p.requires_grad]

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

            x=torch.as_tensor(trainx[idx],device=os.environ.get('SPFNO_DEVICE','cuda'),dtype=torch.float32);y=torch.tensor(trainy[idx],device=os.environ.get('SPFNO_DEVICE','cuda'))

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

    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=os.environ.get('SPFNO_DEVICE','cuda')))

    complete_classification(task,out,d,{p:predict(model,d[p]['X'],batch) for p in ['val','test']},np.arange(task['classes']),extra={'max_epochs':epochs,'epochs_run':actual,'patience':15,'best_epoch':best_epoch,'selection':'fixed source validation macro-F1','restore_best':True,'frozen_backbone_exactly_unchanged':bool(initial_frozen)})



def load_mantis(task,d):

    import sys,hashlib

    sys.path.insert(0,os.environ.get('SPFNO_MANTIS_SOURCE',str(ROOT/'mantis_source/src')))

    from mantis.architecture import MantisV2

    from safetensors.torch import load_file

    path=Path(os.environ.get('SPFNO_MANTIS_CHECKPOINT',str(ROOT/'checkpoints/MantisV2')));lock=json.loads((path/'WEIGHT_LOCK.json').read_text(encoding='utf-8'))

    for name,meta in lock['files'].items():

        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Mantis checkpoint changed')

    cfg=json.loads((path/'config.json').read_text());cfg['device']='cpu';cfg['pre_training']=False;cfg['return_transf_layer']=-1;cfg['output_token']='cls_token'

    backbone=MantisV2(**cfg);backbone.load_state_dict(load_file(str(path/'model.safetensors')),strict=True)

    return MantisClassifier(backbone,d['train']['X'].shape[-1],task['classes'],task['method']=='MantisHead')



def run_mantis(task,out,d,small=False):

    model=load_mantis(task,d).to(os.environ.get('SPFNO_DEVICE','cuda'));frozen=task['method']=='MantisHead'

    dump(out/'model_meta.json',{'weight_lock':json.loads((Path(os.environ.get('SPFNO_MANTIS_CHECKPOINT',str(ROOT/'checkpoints/MantisV2')))/'WEIGHT_LOCK.json').read_text(encoding='utf-8')),'variant':'head_only' if frozen else 'full_finetune','classification_head':'BatchNorm + Linear, same architecture for both variants','token_policy':'all six pretrained transformer blocks, final CLS for both variants','input_adapter':'linear interpolation to512; channels encoded separately, concatenated','trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'unused_pretraining_projection':'prj is not part of downstream classifier and is excluded from optimizer'})

    # Cache deterministic frozen backbone features; train head through the same supervised loop.

    if frozen:

        before={n:p.detach().cpu().clone() for n,p in model.backbone.named_parameters()}

        model.eval();emb={}

        with torch.no_grad():

            for p,v in d.items():

                parts=[]

                for i in range(0,len(v['X']),16):parts.append(model.encode(torch.tensor(v['X'][i:i+16],device=os.environ.get('SPFNO_DEVICE','cuda'))).cpu().numpy())

                emb[p]=dict(v,X=np.concatenate(parts))

        torch.save(model.backbone.state_dict(),out/'frozen_backbone.pt')

        fit_supervised(task,out,emb,model.head,small,batch=64,lr=2e-4,wd=.05)

        assert all(torch.equal(p.detach().cpu(),before[n]) for n,p in model.backbone.named_parameters())

        result=json.loads((out/'result.json').read_text());result['extra']['frozen_backbone_exactly_unchanged']=True;dump(out/'result.json',result)

    else:fit_supervised(task,out,d,model,small,batch=8 if task['dataset']=='ZeMA' else 32,lr=2e-4,wd=.05)
















