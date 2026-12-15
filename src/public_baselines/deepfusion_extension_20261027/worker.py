import os,sys,json,argparse,time,traceback,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent/'five_methods_200e_p15_20261027'
sys.path.append(str(BASE))
from common import ROOT,dump,seed_all,source_digest,classification_metric,complete_classification
from model import DeepFusion
from deep_features import load_deep_views,FEATURES24
import numpy as np
import torch
from torch import nn
import joblib

def predictions(model,x,batch=64):
    model.eval();parts=[]
    with torch.no_grad():
        for a in range(0,len(x),batch):parts.append(model(torch.tensor(x[a:a+batch],device=os.environ.get('SPFNO_DEVICE','cuda'))).softmax(-1).cpu().numpy())
    result=np.concatenate(parts);assert np.isfinite(result).all();return result

def run(task,out,smoke=False):
    seed_all(task['seed']);d,scaler=load_deep_views(task);joblib.dump(scaler,out/'feature_scaler.joblib')
    dump(out/'input_manifest.json',{p:{'shape':list(v['X'].shape),'indices_sha256':hashlib.sha256(v['indices'].tobytes()).hexdigest(),'classes':np.unique(v['y']).tolist()} for p,v in d.items()})
    if smoke:
        d={p:{k:(a[ix] if isinstance(a,np.ndarray) and a.ndim>0 and len(a)==len(v['y']) else a) for k,a in v.items()} for p,v in d.items() for ix in [np.concatenate([np.flatnonzero(v['y']==c)[:8] for c in range(5)])]}
    counts=np.bincount(d['train']['y'],minlength=5);weights=len(d['train']['y'])/(5*counts)
    dump(out/'implementation.json',{'paper':'IEEE11636162','independent_reconstruction':True,'main_variant':'class-weighted, paper-recommended','class_weight_formula':'N/(K*n_c), train only','class_weights':weights.tolist(),'diagnostic_features':FEATURES24+['expert_RSS_'+str(i) for i in range(7)],'assumptions':'REPRODUCTION_NOTES.md','max_epochs':200,'patience':15,'base_source_digest':source_digest(),'extension_source_digest':source_digest()})
    model=DeepFusion().to(os.environ.get('SPFNO_DEVICE','cuda'));criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device=os.environ.get('SPFNO_DEVICE','cuda'),dtype=torch.float32));opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    batch=4 if smoke else 64;maxep=2 if smoke else 200;best=-1.;bad=0;best_epoch=0
    for ep in range(1,maxep+1):
        started=time.time();model.train();order=np.random.permutation(len(d['train']['y']));losses=[]
        if smoke:order=order[:batch*2]
        for a in range(0,len(order),batch):
            ix=order[a:a+batch];x=torch.tensor(d['train']['X'][ix],device=os.environ.get('SPFNO_DEVICE','cuda'));y=torch.tensor(d['train']['y'][ix],device=os.environ.get('SPFNO_DEVICE','cuda'))
            opt.zero_grad(set_to_none=True);loss=criterion(model(x),y);assert torch.isfinite(loss);loss.backward()
            if ep==1 and a==0:
                missing=[n for n,p in model.named_parameters() if p.requires_grad and p.grad is None];assert not missing,missing
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                dump(out/'gradient_audit.json',{'all_trainable_parameters_have_finite_gradients':True})
            opt.step();losses.append(float(loss.detach()))
        score,_=classification_metric(d['val'],predictions(model,d['val']['X'],batch),np.arange(5));s=score['macro_f1']
        if s>best+1e-12:best=s;bad=0;best_epoch=ep;torch.save(model.state_dict(),out/'best.pt')
        else:bad+=1
        row={'epoch':ep,'max_epochs':maxep,'patience':15,'bad_epochs':bad,'loss':float(np.mean(losses)),'val_macro_f1':s,'epoch_seconds':time.time()-started}
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        dump(out/'progress.json',row)
        torch.save({'epoch':ep,'model':model.state_dict(),'optimizer':opt.state_dict(),'best_epoch':best_epoch,'bad_epochs':bad},out/'last_state.pt.tmp');(out/'last_state.pt.tmp').replace(out/'last_state.pt')
        if bad>=15:break
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=os.environ.get('SPFNO_DEVICE','cuda')))
    train_metric,_=classification_metric(d['train'],predictions(model,d['train']['X'],batch),np.arange(5))
    complete_classification(task,out,d,{p:predictions(model,d[p]['X'],batch) for p in ['val','test']},np.arange(5),extra={'variant':'CW','independent_paper_reconstruction':True,'max_epochs':200,'patience':15,'epochs_run':ep,'best_epoch':best_epoch,'restore_best':True,'train_at_selected_checkpoint':train_metric,'assumptions':'REPRODUCTION_NOTES.md','base_source_digest':source_digest()})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();task=json.loads(args.task)
    out=ROOT/('qa_runs' if args.smoke else 'outputs')/task['id'];out.mkdir(parents=True,exist_ok=True)
    start=time.time();dump(out/'status.json',{'status':'running','pid':os.getpid(),'task':task,'smoke':args.smoke,'started_unix':start})
    try:
        run(task,out,args.smoke);dump(out/'status.json',{'status':'complete','task':task,'smoke':args.smoke,'elapsed_seconds':time.time()-start,'source_digest':source_digest()})
    except Exception as e:
        dump(out/'status.json',{'status':'failed','task':task,'error':str(e),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
