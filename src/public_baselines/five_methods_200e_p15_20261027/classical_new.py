import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import joblib
from common import complete_classification



def run_hc2(task,out,d,small=False):
    from views import parent_records
    from aeon.classification.hybrid import HIVECOTEV2
    d=parent_records(d)
    # aeon Catch22's numba path requires uniform float64 series types.
    for v in d.values():v['X']=np.ascontiguousarray(v['X'],dtype=np.float64)
    kwargs={}
    if small:
        kwargs=dict(stc_params={'n_shapelet_samples':20,'max_shapelets':5,'batch_size':20,'estimator':ExtraTreesClassifier(n_estimators=5)},
                    drcif_params={'n_estimators':2,'n_intervals':2},arsenal_params={'n_estimators':2,'n_kernels':84},
                    tde_params={'n_parameter_samples':2,'max_ensemble_size':2,'randomly_selected_params':2})
    model=HIVECOTEV2(random_state=task['seed'],n_jobs=3,**kwargs)
    model.fit(d['train']['X'].transpose(0,2,1),d['train']['y'])
    joblib.dump(model,out/'model.joblib',compress=3)
    complete_classification(task,out,d,{p:model.predict_proba(d[p]['X'].transpose(0,2,1)) for p in ['val','test']},model.classes_,extra={'HC2':'aeon native default four components, no contracted budget','input':'five MA15 cycles concatenated in temporal order; one parent per case','internal_cv':'train parents only'})
