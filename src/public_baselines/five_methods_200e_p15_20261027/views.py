import numpy as np
from common import classification_views,ROOT,PROTOCOL,SOURCES

def load_views(task):
    method=task['method'];dataset=task['dataset'];alias=method
    if method=='SiameseKNN':alias='RF'
    if method=='HAMCP':alias='HydraMR'
    if method.startswith('Mantis'):
        alias={'ESPset':'HydraMR','ZeMA':'GCAEC','Cranfield':'InceptionTime'}[dataset]
    if method=='HC2':alias='InceptionTime'
    if method=='MVHFC':
        from preprocessing import locked_api
        api=locked_api(PROTOCOL);d={}
        for p in ['train','val','test']:
            v=api.load_partition('ZeMA',task['protocol'],task['seed'],p,normalize=False,channel_set='physical14',**SOURCES)
            names=sorted(v['X']);v['X']=np.concatenate([v['X'][n] for n in names],axis=1).astype(np.float32)
            v['y']=v['y'][:,task['target_index']].astype(np.int64);v['channels']=names;d[p]=v
        return d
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
