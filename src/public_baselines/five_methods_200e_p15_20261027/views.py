import numpy as np
from common import classification_views

def load_views(task):
    method=task['method'];dataset=task['dataset'];alias=method
    if method.startswith('Mantis'):
        alias={'ESPset':'HydraMR','ZeMA':'GCAEC','Cranfield':'InceptionTime'}[dataset]
    if method=='HC2':alias='InceptionTime'
    t=dict(task,method=alias);d,_=classification_views(t)
    return d

def parent_records(d):
    """One HC2 case per complete parent; prevents internal CV splitting sibling cycles."""
    result={}
    for p,v in d.items():
        ids=np.unique(v['parent_record']);x=[];y=[]
        for i in ids:
            idx=np.flatnonzero(v['parent_record']==i)
            if len(idx)!=5 or len(np.unique(v['y'][idx]))!=1:raise ValueError('Expected five aligned cycles per parent')
            x.append(v['X'][idx].reshape(-1,1));y.append(v['y'][idx[0]])
        result[p]={'X':np.stack(x),'y':np.array(y),'indices':ids}
    return result
