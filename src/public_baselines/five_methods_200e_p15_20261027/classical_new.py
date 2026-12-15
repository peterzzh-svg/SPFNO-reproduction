import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
import joblib
from common import complete_classification,dump

class HierarchicalELM:
    """Paper-inspired binary hierarchy; 900 hidden UNITS is a disclosed reconstruction assumption."""
    def __init__(self,width=900,alpha=.1,seed=11):self.width=width;self.alpha=alpha;self.seed=seed
    def fit(self,x,y):
        self.classes_=np.unique(y);self.nodes=[];rng=np.random.RandomState(self.seed)
        def build(classes):
            if len(classes)==1:return {'class':int(classes[0])}
            mid=len(classes)//2;left=classes[:mid];right=classes[mid:];ix=np.isin(y,classes)
            w=rng.randn(x.shape[1],self.width)/np.sqrt(x.shape[1]);b=rng.uniform(-1,1,self.width)
            z=np.tanh(x[ix]@w+b);target=np.where(np.isin(y[ix],right),1.,-1.)
            # Stable equivalent ridge solve in primal or dual depending on case count.
            if len(z)<self.width:coef=z.T@np.linalg.solve(z@z.T+self.alpha*np.eye(len(z)),target)
            else:coef=np.linalg.solve(z.T@z+self.alpha*np.eye(self.width),z.T@target)
            node={'w':w,'b':b,'coef':coef,'left':build(left),'right':build(right)};return node
        self.root=build(self.classes_);return self
    def predict_proba(self,x):
        ans=np.zeros((len(x),len(self.classes_)))
        def visit(node,idx,weight):
            if 'class' in node:ans[idx,node['class']]=weight;return
            s=np.tanh(x[idx]@node['w']+node['b'])@node['coef'];q=(s>=0).astype(float)
            visit(node['left'],idx,weight*(1-q));visit(node['right'],idx,weight*q)
        visit(self.root,np.arange(len(x)),np.ones(len(x)));return ans

def run_mvhfc(task,out,d,small=False):
    sc=StandardScaler().fit(d['train']['X']);x={p:sc.transform(v['X']) for p,v in d.items()}
    etc=ExtraTreesClassifier(n_estimators=16 if small else 500,random_state=task['seed'],n_jobs=3,max_features='sqrt').fit(x['train'],d['train']['y'])
    # Paper equations5--7 explicitly use mean importance, not validation-selected top-k.
    importance=etc.feature_importances_;threshold=float(importance.mean())
    sel=np.flatnonzero(importance>=threshold);best=None;search=[]
    assert len(sel)>0
    for alpha in ([.1] if small else [.001,.1,10.]):
        model=HierarchicalELM(24 if small else 900,alpha,task['seed']).fit(x['train'][:,sel],d['train']['y'])
        score=f1_score(d['val']['y'],model.predict_proba(x['val'][:,sel]).argmax(1),average='macro',zero_division=0)
        search.append({'features':len(sel),'threshold':threshold,'rule':'importance >= train mean importance','alpha':alpha,'val_macro_f1':score})
        if best is None or score>best[0]:best=(score,model,sel)
    _,model,sel=best;joblib.dump({'scaler':sc,'selector':sel,'ETC':etc,'HELM':model},out/'model.joblib',compress=3)
    dump(out/'validation_search.json',search)
    complete_classification(task,out,d,{p:model.predict_proba(x[p][:,sel]) for p in ['val','test']},np.arange(task['classes']),extra={'reproduction':'paper-inspired, not author-exact','HELM_assumption':'900 hidden units per binary node, ridge-regularized tanh ELM; manuscript says 900 layers ambiguously','routing':'paper zero-threshold binary paths, one-hot leaves, not calibrated probabilities','FIR':'train mean-importance threshold (equations5--7); native impurity importance substitutes unspecified exclusion/refit mechanism in equation4','fit_only':'train','features':'raw native physical14 concatenated, labels excluded','epochs':'not applicable, closed form'})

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
