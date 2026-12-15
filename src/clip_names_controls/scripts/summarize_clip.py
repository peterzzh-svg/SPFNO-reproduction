"""Provenance-safe report for pure cosine FNO+Qwen+ICon experiments."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np


def collect(root,expected=(11,22,33)):
    groups=defaultdict(dict)
    for p in Path(root).rglob('result.json'):
        if '_QA_NEVER_REPORT' in str(p):continue
        v=json.loads(p.read_text(encoding='utf-8'))
        if v.get('approach')!='clip_similarity_no_classification_ce' or v.get('qa_synthetic'):continue
        sig=json.loads((p.parent/'signature.json').read_text('utf-8'))
        if (v['seed'],v['dataset'],v['target'],v['protocol']) != (sig['seed'],sig['dataset'],sig['target'],sig['protocol']):
            raise ValueError(f'mismatch result/signature: {p}')
        key=(v['dataset'],v['target'],v['protocol'],v['objective'],v['text_model'],
             v['text_mode'],sig.get('knowledge_tier','unknown'),sig['cache_sha256'],sig['code_sha256'],sig['temperature'],
             sig['icon_alpha'],sig['batch'],sig['lr'],sig['epochs'],sig['patience'],
             sig['init_checkpoint_sha256'])
        if v['seed'] in groups[key]:raise ValueError(f'duplicate seed {v["seed"]} for {key}')
        groups[key][v['seed']]=(v['test']['macro_f1'],str(p))
    expected=set(expected);out=[]
    for key,d in sorted(groups.items(),key=lambda kv:str(kv[0])):
        if set(d)-expected:raise ValueError('unexpected seeds')
        ready=set(d)==expected
        x=np.asarray([d[s][0] for s in sorted(d)],dtype=np.float64)
        out.append({'group':key,'seeds':sorted(d),'complete':ready,
                    'missing_seeds':sorted(expected-set(d)),
                    'mean':float(x.mean()) if ready else None,
                    'std':float(x.std(ddof=1)) if ready and len(x)>1 else None,
                    'provisional':x.tolist()})
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs_clip')
    p.add_argument('--expected-seeds',type=int,nargs='+',default=[11,22,33]);a=p.parse_args()
    rows=collect(a.root,a.expected_seeds)
    for x in rows:
        print('COMPLETE' if x['complete'] else 'INCOMPLETE',x['group'][:6],x['mean'],x['std'],'missing',x['missing_seeds'])
    # ZeMA 4-task average per seed. Caches differ per target; compare aligned
    # text modes, code signatures, training recipe (not cache exact SHA).
    groups=defaultdict(dict)
    for x in rows:
        k=x['group']
        if k[0]!='ZeMA':continue
        family=(k[2],k[3],k[4],k[5],k[6],k[8:])
        if k[1] in groups[family]:raise ValueError('duplicate ZeMA target')
        groups[family][k[1]]=x
    for family,items in groups.items():
        if len(items)!=4 or not all(x['complete'] for x in items.values()):
            print('INCOMPLETE ZeMA average',family);continue
        # All rows have same three configured seeds, consistent ordering.
        m=np.asarray([items[k]['provisional'] for k in ('cooler','valve','pump','accumulator')])
        scores=m.mean(axis=0)
        print('ZeMA FOUR TASKS',family,'per_seed',scores.tolist(),'mean',float(scores.mean()),'std',float(scores.std(ddof=1)))
if __name__=='__main__':main()
