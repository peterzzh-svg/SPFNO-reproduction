"""Fail-closed provenance contract for K-LITE style class-name + definition text."""
import json
from pathlib import Path

ESP=['Normal','Unbalance','Faulty sensor','Rubbing','Misalignment']
CRAN=['Backlash1','Backlash2','LackLubrication1','LackLubrication2','Normal',*[f'Spalling{i}' for i in range(1,9)]]
ZEMA={'cooler':['3','20','100'],'valve':['73','80','90','100'],
      'pump':['0','1','2'],'accumulator':['90','100','115','130']}

def class_names(dataset,target):
    if dataset=='ESPset' and target=='main':return ESP
    if dataset=='Cranfield' and target=='main':return CRAN
    if dataset=='ZeMA' and target in ZEMA:return [f'{target} state {x}' for x in ZEMA[target]]
    raise ValueError(f'unknown dataset target: {dataset}/{target}')

def new_template(dataset,target):
    return {'dataset':dataset,'target':target,
        'policy':'class_name + authoritative definition (K-LITE style)',
        'classes':[{'class_id':i,'name':name,'definitions':[
             {'text':'','source_title':'','source_url':'','verified':False,
              'evidence_note':'Supply an actual accessible authoritative definition or an explicitly attributable paraphrase.'}]}
             for i,name in enumerate(class_names(dataset,target))]}

def load_descriptions(file,mode='definitions'):
    data=json.loads(Path(file).read_text(encoding='utf8'))
    expected=class_names(data['dataset'],data['target'])
    cls=data['classes']
    if len(cls)!=len(expected):raise ValueError('class number mismatch')
    texts=[];ids=[]
    for c,e in enumerate(cls):
        if e['class_id']!=c or e['name']!=expected[c]:
            raise ValueError(f'class mapping mismatch at {c}, got {e}')
        if mode=='names':
            texts.append(f'Industrial condition label: {e["name"]}.');ids.append(c)
        elif mode=='definitions':
            defs=e.get('definitions',[])
            if not defs:raise ValueError(f'missing definition class {c}')
            for row in defs:
                if not row.get('verified') or not row.get('text','').strip() or not row.get('source_url','').startswith(('https://','http://')):
                    raise ValueError(f'class {c} has unverified/unsourced definition; refuse formal API cache')
                texts.append('Industrial fault or condition: '+e['name']+'. Definition: '+row['text'].strip())
                ids.append(c)
        else:raise ValueError(mode)
    return data,texts,ids
