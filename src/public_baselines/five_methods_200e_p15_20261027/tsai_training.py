import os
import json

import numpy as np

import torch



from common import dump




def log_epoch(out,epoch,loss,seconds,**kwargs):

    row={'epoch':epoch,'loss':float(loss),'epoch_seconds':float(seconds),**kwargs}

    with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

    dump(out/'progress.json',row)



def tensor_input(task,x):

    a=torch.as_tensor(x,dtype=torch.float32,device=os.environ.get('SPFNO_DEVICE','cuda'))

    return a.transpose(1,2) if task['dataset']=='Cranfield' else a



def predict_model(model,task,x,batch=64,reconstruction=False):

    model.eval();result=[]

    with torch.no_grad():

        for a in range(0,len(x),batch):

            z=model(tensor_input(task,x[a:a+batch]))

            if isinstance(z,tuple):z=z[1] if reconstruction else z[0]

            if not reconstruction:z=z.softmax(-1)

            if not torch.isfinite(z).all():raise ValueError('Nonfinite neural output')

            result.append(z.cpu().numpy())

    return np.concatenate(result)




