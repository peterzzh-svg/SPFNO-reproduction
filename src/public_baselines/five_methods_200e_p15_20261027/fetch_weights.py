import json,time,hashlib,requests
from pathlib import Path
R=Path(__file__).resolve().parent
meta=json.loads((R/'MANTIS_HF_METADATA.json').read_text());rev=meta['sha']
root=R/'checkpoints/MantisV2';root.mkdir(parents=True,exist_ok=True)
api=f'https://hf-mirror.com/api/models/paris-noah/MantisV2/tree/{rev}?recursive=true&expand=true'
resp=requests.get(api,timeout=45);resp.raise_for_status();tree=resp.json()
(root/'UPSTREAM_FILES.json').write_text(json.dumps(tree,indent=2),encoding='utf-8')
files={x['path']:x for x in tree};lock={'repo':'paris-noah/MantisV2','revision':rev,'files':{}}
for name in ['config.json','model.safetensors']:
 p=root/name;entry=files[name];expected=entry.get('lfs',{}).get('oid')
 if not p.exists():
  url=f'https://hf-mirror.com/paris-noah/MantisV2/resolve/{rev}/{name}?download=true&fresh={int(time.time())}'
  response=requests.get(url,timeout=120);response.raise_for_status();p.write_bytes(response.content)
 actual=hashlib.sha256(p.read_bytes()).hexdigest()
 if expected and actual!=expected:raise ValueError('LFS SHA256 mismatch '+name)
 lock['files'][name]={'sha256':actual,'expected_lfs_sha256':expected,'bytes':p.stat().st_size}
 print(name,p.stat().st_size,actual,flush=True)
(root/'WEIGHT_LOCK.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
