import sys,time,json,gc,math
import numpy as np
import torch
from torch import nn
from fastai.callback.core import CancelFitException
from common import ROOT,dump,seed_all,classification_metric,complete_classification,complete_anomaly
from baseline_models import make_model

def log_epoch(out,epoch,loss,seconds,**kwargs):
    row={'epoch':epoch,'loss':float(loss),'epoch_seconds':float(seconds),**kwargs}
    with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    dump(out/'progress.json',row)

def tensor_input(task,x):
    a=torch.as_tensor(x,dtype=torch.float32,device='cuda')
    return a.transpose(1,2) if task['dataset']=='Cranfield' else a

def predict_model(model,task,x,batch=64,reconstruction=False):
    model.eval();result=[]
    with torch.no_grad():
        for a in range(0,len(x),batch):
            z=model(tensor_input(task,x[a:a+batch]))
            if isinstance(z,tuple):z=z[1] if reconstruction else z[0]
            if not reconstruction:z=z.softmax(-1)
            if not torch.isfinite(z).all():raise ValueError('Nonfinite neural output')
            result.append(z.cpu().numpy())
    return np.concatenate(result)

def train_tsai(task,out,d,small=False):
    from fastai.data.core import DataLoaders
    from fastai.learner import Learner
    from fastai.losses import CrossEntropyLossFlat
    from fastai.callback.core import Callback
    import fastai.callback.schedule
    from torch.utils.data import TensorDataset
    model=make_model(task['dataset'],task['method'],13)
    datasets=[TensorDataset(torch.tensor(d[p]['X']).transpose(1,2),torch.tensor(d[p]['y'])) for p in ['train','val']]
    dls=DataLoaders.from_dsets(*datasets,bs=64,num_workers=0,device=torch.device('cuda'))
    best=[-1.]; bad=[0]
    class RecordSelection(Callback):
        def before_epoch(self):self.started=time.time()
        def after_epoch(self):
            pred=predict_model(self.learn.model,task,d['val']['X'])
            met,_=classification_metric(d['val'],pred,np.arange(13))
            score=met['macro_f1']
            if score>best[0]:best[0]=score;bad[0]=0;torch.save(self.learn.model.state_dict(),out/'best.pt')
            else:bad[0]+=1
            loss=float(self.learn.recorder.log[1]) if len(self.learn.recorder.log)>1 else 0.
            log_epoch(out,int(self.epoch)+1,loss,time.time()-self.started,val_macro_f1=score,patience=15,bad_epochs=bad[0])
            if bad[0]>=15:raise CancelFitException()
    learn=Learner(dls,model,loss_func=CrossEntropyLossFlat(),cbs=[RecordSelection()])
    with learn.no_bar(),learn.no_logging():learn.fit_one_cycle(1 if small else 200)
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cuda'))
    complete_classification(task,out,d,{p:predict_model(model,task,d[p]['X']) for p in ['val','test']},np.arange(13),extra={'backend':'tsai0.4.1 + fastai native fit_one_cycle','epochs':1 if small else 200})
