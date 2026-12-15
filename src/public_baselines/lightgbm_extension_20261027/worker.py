"""Call the unmodified PEECOM authors' LightGBM factory on the locked data protocol."""
import sys,os,json,time,argparse,hashlib,importlib.util,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
sys.path.append(str(Path(__file__).resolve().parent.parent/'five_methods_200e_p15_20261027'))
from common import ROOT,dump,seed_all,source_digest,classification_views,complete_classification
import numpy as np
import pandas as pd
import joblib
import lightgbm

def load_author():
    source=Path(__file__).resolve().parent
    lock=json.loads((source/'AUTHOR_LOCK.json').read_text(encoding='utf-8'));path=source/'author/compare_lightgbm_baseline.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==lock['script_sha256']
    assert lightgbm.__version__==lock['lightgbm_version']
    spec=importlib.util.spec_from_file_location('published_lightgbm',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.LGBM_FIXED_PARAMS==lock['original_parameters']
    return module,lock

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();task=json.loads(args.task)
    # QA uses the complete author model and actual complete partitions, in a separate directory.
    out=ROOT/('qa_runs' if args.smoke else 'outputs')/task['id'];out.mkdir(parents=True,exist_ok=True);start=time.time()
    dump(out/'status.json',{'status':'running','pid':os.getpid(),'task':task,'smoke':args.smoke,'started_unix':start})
    try:
        seed_all(task['seed']);d,_=classification_views(dict(task,method='CatBoost'))
        names=d['train']['feature_names'];assert len(names)==122
        x={p:pd.DataFrame(v['X'],columns=names) for p,v in d.items()}
        module,lock=load_author()
        # The only learning-configuration override is the user-requested seed11/22/33.
        module.LGBM_FIXED_PARAMS=dict(module.LGBM_FIXED_PARAMS,random_state=task['seed'])
        fitted=module.fit_fixed_model(x['train'],d['train']['y']);model=fitted['model']
        expected=dict(lock['original_parameters'],random_state=task['seed'])
        actual=model.get_params();assert all(actual[k]==v for k,v in expected.items())
        assert np.array_equal(model.classes_,np.arange(task['classes']))
        dump(out/'input_manifest.json',{p:{'shape':list(v['X'].shape),'classes':np.unique(v['y']).tolist(),'indices_sha256':hashlib.sha256(v['indices'].tobytes()).hexdigest()} for p,v in d.items()})
        dump(out/'author_call.json',{'source_sha256':lock['script_sha256'],'function':'fit_fixed_model','source_modified':False,'factory_parameters':expected,'library_version':lightgbm.__version__,'feature_names':names,'additional_transform':'none','tuning':False,'feature_selection':False,'early_stopping':False,'only_parameter_override':'random_state = task seed','protocol_adaptations':['locked mixed/strict seeds11/22/33','14 physical channels ->122 author features instead of original17 channels ->148','four physical component targets; stable_flag excluded']})
        joblib.dump(model,out/'model.joblib',compress=3)
        complete_classification(task,out,d,{p:model.predict_proba(x[p]) for p in ['val','test']},model.classes_,extra={'implementation':'unmodified author fit_fixed_model + official lightgbm4.6.0','author_source':lock['archive_doi'],'source_sha256':lock['script_sha256'],'n_estimators':300,'training_epochs':'not applicable; original300 boosted trees','no_algorithm_changes':True,'no_hyperparameter_search':True,'only_parameter_override':'task random seed','original_feature_protocol_changed':'author14-channel122 features, existing locked full-class partitions'})
        dump(out/'status.json',{'status':'complete','task':task,'smoke':args.smoke,'elapsed_seconds':time.time()-start,'source_digest':source_digest(),'author_script_sha256':lock['script_sha256']})
    except Exception as e:
        dump(out/'status.json',{'status':'failed','task':task,'error':str(e),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
