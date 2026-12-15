import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import argparse,json,time,traceback
import numpy as np
from common import ROOT,dump,seed_all,source_digest
from views import load_views

def reduce_view(d,task):
 ans={}
 for p,v in d.items():
  if 'parent_record' in v:
   ids=[]
   for k in range(task['classes']):ids.extend(np.unique(v['parent_record'][v['y']==k])[:3])
   ix=np.flatnonzero(np.isin(v['parent_record'],ids))
  else:ix=np.concatenate([np.flatnonzero(v['y']==k)[:8] for k in range(task['classes'])])
  ans[p]={n:(a[ix] if isinstance(a,np.ndarray) and a.ndim>0 and len(a)==len(v['y']) else a) for n,a in v.items()}
 return ans

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();task=json.loads(args.task)
 out=ROOT/('qa_runs' if args.smoke else 'outputs')/task['id'];out.mkdir(parents=True,exist_ok=True)
 if (out/'result.json').exists() and not args.smoke:return
 start=time.time();dump(out/'status.json',{'status':'running','pid':os.getpid(),'task':task,'smoke':args.smoke,'started_unix':start})
 try:
  seed_all(task['seed']);d=load_views(task)
  for p,v in d.items():
   if not np.isfinite(v['X']).all():raise ValueError('Nonfinite input')
   if set(np.unique(v['y']))!=set(range(task['classes'])):raise ValueError('Missing class '+p)
  if args.smoke:d=reduce_view(d,task)
  dump(out/'input_manifest.json',{p:{'shape':list(v['X'].shape),'samples':len(v['y']),'indices_sha256':__import__('hashlib').sha256(v['indices'].tobytes()).hexdigest()} for p,v in d.items()})
  method=task['method']
  if method in ['RF','PEECOM','CatBoost','RAVEN','HydraMR']:
   from features import run_features;run_features(task,out,d,args.smoke)
  elif method=='HC2':
   from classical_new import run_hc2
   run_hc2(task,out,d,args.smoke)
  elif method=='GCAEC':
   from baseline_models import GCAEC
   from training import fit_supervised
   import torch
   model=GCAEC(task['classes']).to(os.environ.get('SPFNO_DEVICE','cuda'));opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.98),eps=1e-9)
   fit_supervised(task,out,d,model,args.smoke,batch=8,aux=True,opt=opt)
  elif method=='MantisHead':
   from training import run_mantis
   run_mantis(task,out,d,args.smoke)
  else:raise ValueError('Method is not a reported comparison: '+method)
  dump(out/'status.json',{'status':'complete','task':task,'smoke':args.smoke,'elapsed_seconds':time.time()-start,'source_digest':source_digest()})
  print('COMPLETE',task['id'],flush=True)
 except Exception as e:
  dump(out/'status.json',{'status':'failed','task':task,'error':str(e),'traceback':traceback.format_exc(),'elapsed_seconds':time.time()-start});raise
if __name__=='__main__':main()
