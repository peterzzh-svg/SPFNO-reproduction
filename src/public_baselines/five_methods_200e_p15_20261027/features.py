import sys, hashlib
from pathlib import Path
import numpy as np
import joblib
from common import ROOT,complete_classification,classification_metric,dump

def hydramr_features(d,seed,out,small=False):
    import torch
    from numba import njit,set_num_threads
    from sklearn.preprocessing import StandardScaler
    upstream=Path(__import__('os').environ.get('SPFNO_UPSTREAM_DIR',str(ROOT/'repos')))
    sys.path.insert(0,str(upstream/'angus924__hydra/code'))
    from hydra import Hydra,SparseScaler
    sys.path.insert(0,str(upstream/'ChangWeiTan__MultiRocket'))
    from multirocket.multirocket import fit,transform
    set_num_threads(int(__import__('os').environ.get('NUMBA_NUM_THREADS','3')))
    @njit
    def set_seed(s):np.random.seed(s)
    x={p:np.ascontiguousarray(v['X'][:,:,0],dtype=np.float64) for p,v in d.items()}
    hydra=Hydra(x['train'].shape[1],k=8,g=4 if small else 64,seed=seed)
    hx={}
    with torch.no_grad():
        for p in d:hx[p]=hydra.batch(torch.tensor(x[p][:,None,:],dtype=torch.float32),batch_size=16)
    hs=SparseScaler();hs.fit(hx['train'])
    hx={p:hs.transform(a).numpy().astype(np.float32) for p,a in hx.items()}
    nf=168 if small else 6250
    set_seed(seed);b=fit(x['train'],num_features=nf)
    set_seed(seed+1009);b1=fit(np.ascontiguousarray(np.diff(x['train'],axis=1)),num_features=nf)
    mx={p:transform(x[p],np.ascontiguousarray(np.diff(x[p],axis=1)),b,b1,4) for p in d}
    if not all(np.isfinite(v).all() for v in mx.values()):raise ValueError('Nonfinite MR transform')
    ms=StandardScaler().fit(mx['train'])
    result={p:np.concatenate([hx[p],ms.transform(mx[p]).astype(np.float32)],axis=1) for p in d}
    joblib.dump({'hydra':hydra,'hydra_scaler':hs,'mr_raw_parameters':b,'mr_diff_parameters':b1,'mr_scaler':ms},out/'feature_transform.joblib',compress=3)
    digest=hashlib.sha256(hydra.W.numpy().tobytes()+b[-1].tobytes()+b1[-1].tobytes()).hexdigest()
    dump(out/'feature_meta.json',{'random_parameters_sha256':digest,'dim':result['train'].shape[1],'fit_partition':'train','seed':seed})
    return result

def ridge_fixed_validation(task,out,d,f):
    # Exact multi-output ridge least squares with intercept, +/-1 label coding.
    # Reuse one train Gram eigendecomposition across the fixed alpha grid.
    from scipy.linalg import eigh
    classes=np.arange(task['classes']);x=np.asarray(f['train'],dtype=np.float64)
    mu=x.mean(0);x-=mu
    y=2*(d['train']['y'][:,None]==classes).astype(np.float64)-1;ym=y.mean(0);y-=ym
    eig,q=eigh(x@x.T,check_finite=False,overwrite_a=True);eig=np.maximum(eig,0)
    qty=q.T@y;val=np.asarray(f['val'],dtype=np.float64)-mu
    vq=(val@x.T)@q
    candidates=[]
    for alpha in np.logspace(-3,3,10):
        score=vq@(qty/(eig[:,None]+alpha))+ym
        metric,_=classification_metric(d['val'],score,classes,False)
        candidates.append((metric['macro_f1'],float(alpha)))
    _,alpha=max(candidates,key=lambda a:(a[0],-a[1]))
    coef=x.T@(q@(qty/(eig[:,None]+alpha)))
    pred={p:(np.asarray(f[p],dtype=np.float64)-mu)@coef+ym for p in ['val','test']}
    np.savez_compressed(out/'ridge_model.npz',coef=coef,mean=mu,target_mean=ym,classes=classes,alpha=alpha)
    dump(out/'validation_search.json',[{'macro_f1':a,'alpha':b} for a,b in candidates])
    complete_classification(task,out,d,pred,classes,False,{'selected_alpha':alpha,'ridge_implementation':'dual_eigendecomposition_fixed_validation'})

def run_features(task,out,d,small=False):
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest,f_classif
    from sklearn.ensemble import RandomForestClassifier
    method=task['method'];seed=task['seed']
    if method=='HydraMR':
        f=hydramr_features(d,seed,out,small)
        return ridge_fixed_validation(task,out,d,f)
    if method=='RAVEN':
        import pywt
        from concurrent.futures import ThreadPoolExecutor
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        scales=np.random.RandomState(seed).uniform(.1,500,12 if small else 300)
        def row(a):
            c,_=pywt.cwt(a,scales,'morl',method='conv')
            return np.trapezoid(c,axis=1)
        f={}
        for p,v in d.items():
            with ThreadPoolExecutor(max_workers=3) as pool:f[p]=np.stack(list(pool.map(row,v['X'][:,:,0])))
        clf=LinearDiscriminantAnalysis().fit(f['train'],d['train']['y'])
        joblib.dump({'classifier':clf,'scales':scales},out/'model.joblib',compress=3)
        return complete_classification(task,out,d,{p:clf.predict_proba(f[p]) for p in ['val','test']},clf.classes_)
    f={p:v['X'] for p,v in d.items()};transformers=[]
    if method in ['RF','PEECOM']:
        sc=StandardScaler().fit(f['train']);f={p:sc.transform(x) for p,x in f.items()};transformers.append(sc)
        if method=='PEECOM':
            fs=SelectKBest(f_classif,k=50).fit(f['train'],d['train']['y'])
            f={p:fs.transform(x) for p,x in f.items()};transformers.append(fs)
        grid=[2,3,4,5] if method=='RF' else [None]
        best=None;search=[]
        for mf in grid:
            clf=RandomForestClassifier(n_estimators=8 if small else (1000 if method=='RF' else 200),
                max_features=mf if mf is not None else 'sqrt',class_weight='balanced' if method=='PEECOM' else None,
                random_state=seed,n_jobs=3).fit(f['train'],d['train']['y'])
            metric,_=classification_metric(d['val'],clf.predict_proba(f['val']),clf.classes_)
            search.append({'max_features':mf,'macro_f1':metric['macro_f1']})
            if best is None or metric['macro_f1']>best[0]:best=(metric['macro_f1'],clf)
        clf=best[1];dump(out/'validation_search.json',search)
    elif method=='CatBoost':
        from catboost import CatBoostClassifier
        clf=CatBoostClassifier(iterations=8 if small else 300,learning_rate=.05,depth=6,l2_leaf_reg=3,
            auto_class_weights='Balanced',random_seed=seed,thread_count=3,verbose=False,allow_writing_files=False)
        clf.fit(f['train'],d['train']['y'])
    else:raise ValueError(method)
    joblib.dump({'transforms':transformers,'classifier':clf},out/'model.joblib',compress=3)
    complete_classification(task,out,d,{p:clf.predict_proba(f[p]) for p in ['val','test']},clf.classes_)
