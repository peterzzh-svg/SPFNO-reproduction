"""Cranfield InceptionTime with source-validation plateau learning-rate scheduling."""
import os,sys,json,time,argparse,traceback,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent/'five_methods_200e_p15_20261027'
sys.path.append(str(BASE))
import numpy as np
import torch
from common import ROOT,dump,seed_all,classification_metric,complete_classification
from views import load_views
from baseline_models import make_model
from tsai_training import predict_model,log_epoch

def digest():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

class PlateauPolicy:
    def __init__(self):self.best=-1.;self.bad=0;self.lr_bad=0
    def step(self,score,lr):
        improved=score>self.best+1e-12
        if improved:self.best=score;self.bad=0;self.lr_bad=0
        else:self.bad+=1;self.lr_bad+=1
        new_lr=lr
        if self.lr_bad>=5:new_lr=max(1e-6,lr*.5);self.lr_bad=0
        return improved,new_lr,self.bad>=15

def run(task,out,smoke=False):
    from fastai.data.core import DataLoaders
    from fastai.learner import Learner
    from fastai.losses import CrossEntropyLossFlat
    from fastai.callback.core import Callback,CancelFitException
    import importlib
    importlib.import_module('fastai.callback.progress')
    from torch.utils.data import TensorDataset
    seed_all(task['seed']);d=load_views(task)
    assert task['implementation_source_digest']==digest()
    dump(out/'input_manifest.json',{p:{'shape':list(v['X'].shape),'indices_sha256':hashlib.sha256(v['indices'].tobytes()).hexdigest(),'parent_record_sha256':hashlib.sha256(v['parent_record'].tobytes()).hexdigest(),'classes':np.unique(v['y']).tolist()} for p,v in d.items()})
    if smoke:
        for v in d.values():
            ix=np.concatenate([np.flatnonzero(v['y']==c)[:10] for c in range(13)])
            for k in ['X','y','parent_record']:v[k]=v[k][ix]
    model=make_model('Cranfield','InceptionTime',13)
    datasets=[TensorDataset(torch.tensor(d[p]['X']).transpose(1,2),torch.tensor(d[p]['y'])) for p in ['train','val']]
    dls=DataLoaders.from_dsets(*datasets,bs=64,num_workers=0,device=torch.device(os.environ.get('SPFNO_DEVICE','cuda')))
    policy=PlateauPolicy();selected=[0];maxep=2 if smoke else 200
    class RecordSelection(Callback):
        def before_epoch(self):self.started=time.time();self.epoch_lr=float(self.learn.opt.hypers[0]['lr'])
        def after_epoch(self):
            pred=predict_model(self.learn.model,task,d['val']['X'])
            met,_=classification_metric(d['val'],pred,np.arange(13));score=met['macro_f1']
            improved,newlr,stop=policy.step(score,self.epoch_lr)
            if improved:
                selected[0]=int(self.epoch)+1;torch.save(self.learn.model.state_dict(),out/'best.pt')
            if newlr!=self.epoch_lr:self.learn.opt.set_hyper('lr',newlr)
            loss=float(self.learn.recorder.log[1])
            log_epoch(out,int(self.epoch)+1,loss,time.time()-self.started,val_macro_f1=score,
                max_epochs=maxep,patience=15,bad_epochs=policy.bad,best_epoch=selected[0],best_val_macro_f1=policy.best,
                lr=self.epoch_lr,next_lr=newlr,lr_reduced=newlr<self.epoch_lr,scheduler='source_val_F1_plateau_factor0.5_patience5_min1e-6')
            torch.save({'epoch':int(self.epoch)+1,'model':self.learn.model.state_dict(),'optimizer':self.learn.opt.state_dict(),'best_epoch':selected[0],'bad_epochs':policy.bad},out/'last_state.pt.tmp');(out/'last_state.pt.tmp').replace(out/'last_state.pt')
            if stop:raise CancelFitException()
    learn=Learner(dls,model,loss_func=CrossEntropyLossFlat(),lr=.001,cbs=[RecordSelection()])
    dump(out/'repair_config.json',{'changed':'replace fit_one_cycle200 pct_start.25 with validation-plateau LR policy','lr_initial':.001,'factor':.5,'lr_patience':5,'lr_min':1e-6,'max_epochs':maxep,'early_stop_patience':15,'unchanged':['native tsai InceptionTime architecture','fastai default optimizer and weight decay','batch64','current-only MA15 inputs','locked partitions','parent-record mean-probability evaluation'],'test_used_for_scheduler':False,'author_recipe_exact':False,'reason':'one-cycle warmup to epoch50 conflicted with P15; avoid stopping before LR decay'})
    with learn.no_bar(),learn.no_logging():learn.fit(maxep,lr=.001)
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=os.environ.get('SPFNO_DEVICE','cuda')))
    tr,_=classification_metric(d['train'],predict_model(model,task,d['train']['X']),np.arange(13))
    complete_classification(task,out,d,{p:predict_model(model,task,d[p]['X']) for p in ['val','test']},np.arange(13),extra={'backend':'tsai0.4.1 + fastai native fit; repaired validation plateau scheduler','max_epochs':maxep,'patience':15,'best_epoch':selected[0],'epochs_run':int(learn.epoch)+1,'restore_best':True,'train_at_selected_checkpoint':tr,'implementation_source_digest':digest(),'supersedes_task_id':task['supersedes_task_id'],'author_recipe_exact':False})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();t=json.loads(a.task)
    out=ROOT/('qa_runs' if a.smoke else 'outputs')/t['id'];out.mkdir(parents=True,exist_ok=True);dump(out/'status.json',{'status':'running','pid':os.getpid(),'task':t})
    try:run(t,out,a.smoke);dump(out/'status.json',{'status':'complete','task':t})
    except Exception as e:
        dump(out/'status.json',{'status':'failed','task':t,'error':str(e),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
