import sys,json,subprocess,hashlib
from pathlib import Path
import numpy as np
from common import ROOT,dump
from worker import PlateauPolicy,digest,BASE
from views import load_views

def main():
    a=PlateauPolicy();lr=.001;trace=[]
    for score in [0.5]*16:
        improved,newlr,stop=a.step(score,lr);trace.append({'bad':a.bad,'lr_before':lr,'lr_after':newlr,'stop':stop});lr=newlr
    assert not any(x['stop'] for x in trace[:-1]) and trace[-1]['stop']
    assert trace[5]['lr_after']==.0005 and trace[10]['lr_after']==.00025
    a.step(.6,lr);assert a.bad==0 and a.lr_bad==0
    dump(ROOT/'SCHEDULER_POLICY_TEST.json',{'status':'PASS','trace':trace,'improvement_resets_both_counters':True})
    tasks=[];bindings=[];dig=digest()
    for t in json.loads((BASE/'TASK_PLAN.json').read_text())['tasks']:
        if t['dataset']!='Cranfield' or t['method']!='InceptionTime':continue
        n=dict(t,id=t['id']+'_LRfix',supersedes_task_id=t['id'],project_root=str(ROOT),worker_script=str(ROOT/'worker.py'),implementation_source_digest=dig,max_epochs=200,patience=15,gpu_reserve_mb=2500)
        d=load_views(n);old=BASE/'outputs'/t['id'];assert (old/'result.json').exists()
        for p,v in d.items():assert set(np.unique(v['y']))==set(range(13))
        bindings.append({'id':n['id'],'indices':{p:hashlib.sha256(v['indices'].tobytes()).hexdigest() for p,v in d.items()}});tasks.append(n)
    assert len(tasks)==6
    dump(ROOT/'TASK_PLAN.json',{'tasks':tasks,'source_digest':dig});dump(ROOT/'DATA_BINDINGS.json',bindings)
    for proto in ['mixed','strict']:
        t=next(t for t in tasks if t['protocol']==proto and t['seed']==11)
        with (ROOT/f'qa_{proto}.log').open('w') as f:subprocess.run([sys.executable,str(ROOT/'worker.py'),'--task',json.dumps(t),'--smoke'],stdout=f,stderr=f,check=True)
    assert digest()==dig
    dump(ROOT/'CLOUD_VALIDATION.json',{'status':'PASS','source_digest':dig,'bindings':6,'real_data_smokes':2,'policy_test':'PASS','test_scores_not_used_for_decisions':True})
    print('PASS',flush=True)
if __name__=='__main__':main()
