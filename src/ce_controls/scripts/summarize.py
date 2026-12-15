"""Strict group-aware summary. NEVER merge distinct losses, text modes or caches."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np


def collect(root,expected_seeds=(11,22,33)):
    groups=defaultdict(dict)
    for result_file in Path(root).rglob('result.json'):
        if '_QA_NEVER_REPORT' in str(result_file):
            continue
        r=json.loads(result_file.read_text(encoding='utf-8'))
        if r.get('qa_synthetic'):
            continue
        sig_file=result_file.parent/'signature.json'
        if not sig_file.exists():
            raise RuntimeError(f'Missing signature: {sig_file}')
        s=json.loads(sig_file.read_text(encoding='utf-8'))
        for key in ('dataset','target','seed','protocol','semantic_weight','temperature','icon_alpha','contrast_loss'):
            if r[key]!=s[key]:
                raise RuntimeError(f'Result/signature mismatch at {result_file}: {key}')
        if bool(r['semantic_weight'])!=bool(s['cache_sha256']):
            raise RuntimeError(f'Unexpected semantic/cache pair at {result_file}')
        key=(r['dataset'],r['target'],r['protocol'],r['contrast_loss'],
             float(r['semantic_weight']),float(r['icon_alpha']),float(r['temperature']),
             int(r['physical_batch']),r.get('text_model'),r.get('text_mode'),
             s.get('cache_sha256'),s.get('code_sha256'),s.get('learning_rate'),
             s.get('epochs'),s.get('patience'),s.get('init_checkpoint_sha256'),
             s.get('knowledge_tier',r.get('knowledge_tier')))
        seed=int(r['seed'])
        if seed in groups[key]:
            raise RuntimeError(f'Duplicate seed {seed} in same experimental group: {result_file}')
        groups[key][seed]=(float(r['test']['macro_f1']),str(result_file))
    rows=[]
    expected=set(expected_seeds)
    for key,vals in sorted(groups.items(),key=lambda kv:str(kv[0])):
        actual=set(vals)
        if not actual.issubset(expected):
            raise RuntimeError(f'Unexpected seed(s) {sorted(actual-expected)} for {key}')
        ready=actual==expected
        x=np.array([vals[s][0] for s in sorted(actual)],dtype=np.float64)
        rows.append({'group':key,'seeds':sorted(actual),'complete':ready,
                     'missing_seeds':sorted(expected-actual),
                     'mean':float(x.mean()) if ready else None,
                     'std':float(x.std(ddof=1)) if ready and len(x)>1 else None,
                     'provisional_values':[float(v) for v in x],
                     'files':[vals[s][1] for s in sorted(actual)]})
    return rows



def collect_zema_aggregate(rows,expected_seeds=(11,22,33)):
    """Equal weight the four ZeMA target scores per seed, then seed mean/std."""
    targets={'cooler','valve','pump','accumulator'}
    bins=defaultdict(list)
    for row in rows:
        k=row['group']
        if k[0]!='ZeMA':continue
        # Same protocol/loss/params/text mode; each task has its own cache SHA.
        family=(k[0],k[2],k[3],k[4],k[5],k[6],k[7],k[8],k[9],k[11],k[12],k[13],k[14],k[15],k[16])
        bins[family].append(row)
    result=[]
    for k,items in sorted(bins.items(),key=lambda x:str(x[0])):
        if set(r['group'][1] for r in items)!=targets or len(items)!=4:
            result.append({'key':k,'complete':False,'reason':'Missing or ambiguous ZeMA task cache, require exactly one each of four targets'})
            continue
        if not all(r['complete'] for r in items):
            result.append({'key':k,'complete':False,'reason':'At least one ZeMA task is missing seed(s)'})
            continue
        scores={t:{} for t in targets}
        for row in items:
            target=row['group'][1]
            for seed,score in zip(row['seeds'],row['provisional_values']):scores[target][seed]=score
        sample=[]
        for sd in expected_seeds:
            sample.append(float(np.mean([scores[t][sd] for t in sorted(targets)])))
        x=np.array(sample)
        result.append({'key':k,'complete':True,'seeds':list(expected_seeds),
                       'per_seed_four_task_average':sample,
                       'mean':float(x.mean()),'std':float(x.std(ddof=1)) if len(x)>1 else None})
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='outputs')
    p.add_argument('--expected-seeds',nargs='+',type=int,default=[11,22,33])
    a=p.parse_args()
    rows=collect(a.root,a.expected_seeds)
    for r in rows:
        if r['complete']:
            print('COMPLETE',r['group'],'seeds=',r['seeds'],
                  'macro_f1_mean=',round(r['mean'],6),
                  'sample_std=',round(r['std'],6) if r['std'] is not None else 'NA')
        else:
            print('INCOMPLETE (NO aggregate)',r['group'],
                  'observed=',r['seeds'],'missing=',r['missing_seeds'],
                  'provisional_only=',r['provisional_values'])
    for z in collect_zema_aggregate(rows,a.expected_seeds):
        if z['complete']:
            print('ZeMA FOUR-TASK AVERAGE COMPLETE',z['key'],
                  'per_seed=',z['per_seed_four_task_average'],
                  'mean=',round(z['mean'],6),
                  'sample_std=',round(z['std'],6) if z['std'] is not None else 'NA')
        else:
            print('ZeMA FOUR-TASK AVERAGE INCOMPLETE',z['key'],z['reason'])

if __name__=='__main__':main()
