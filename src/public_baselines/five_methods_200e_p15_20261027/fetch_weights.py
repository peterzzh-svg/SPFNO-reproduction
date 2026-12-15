"""Download the recorded MantisV2 revision from Hugging Face into an external directory."""
from pathlib import Path
import argparse,hashlib,json

def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True,type=Path)
    args=p.parse_args()
    from huggingface_hub import hf_hub_download
    source=json.loads((Path(__file__).parent/'MANTIS_UPSTREAM.json').read_text(encoding='utf-8'))
    dest=args.destination.resolve();dest.mkdir(parents=True,exist_ok=True)
    lock={'repo':source['model_repo'],'revision':source['model_revision'],'files':{}}
    for name in ['config.json','model.safetensors']:
        path=Path(hf_hub_download(repo_id=source['model_repo'],revision=source['model_revision'],filename=name,local_dir=dest))
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        lock['files'][name]={'sha256':digest,'bytes':path.stat().st_size}
    (dest/'WEIGHT_LOCK.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
    print(dest)

if __name__=='__main__':main()
