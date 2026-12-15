"""Audit actual forward/parameters of this FNO against user's archived original source.
Does not use, copy, or include any U models in the deliverable.
"""
import argparse,zipfile,tempfile,sys
from pathlib import Path
import torch
from fno_semantic.original_fno import MainFNO

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        files=['source/src/__init__.py','source/src/models.py','source/src/deterministic_pool.py']
        (root/'source').mkdir(parents=True,exist_ok=True)
        (root/'source'/'__init__.py').write_text('')
        with zipfile.ZipFile(a.archive) as z:
            for src in files:
                data=z.read('code/fno/'+src)
                dest=root/src;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        sys.path.insert(0,str(root))
        from source.src.models import SpectrumClassifier,cached_coordinate_grid
        from source.src.deterministic_pool import adaptive_avg_pool1d,adaptive_max_pool1d
        torch.set_num_threads(2)
        for ds,n,ch,cl in [('ESPset',6100,1,5),('ZeMA',1000,14,3),('Cranfield',400,1,13)]:
            torch.manual_seed(41);got=MainFNO(ds,ch,cl)
            torch.manual_seed(41);ref=SpectrumClassifier('fno',width=64,modes=128,depth=4,num_classes=cl)
            if ch!=1:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(torch.initial_seed()+9173)
                    ref.backbone.lift=torch.nn.Conv1d(ch+1,64,1)
            a1=got.original.state_dict();b1=ref.state_dict()
            assert set(a1)==set(b1) and all(torch.equal(a1[k],b1[k]) for k in a1)
            got.eval();ref.eval()
            x=torch.randn(1,n,ch)
            with torch.no_grad():
                expected=ref(x[:,:,0]) if ds=='ESPset' else None
                if expected is None:
                    b=ref.backbone;q=cached_coordinate_grid(b,x[:,:,0]);h=b.lift(torch.cat([x.transpose(1,2),q],1))
                    for layer in b.layers:h=h+.5*layer(h)
                    expected=ref.head(torch.cat([adaptive_avg_pool1d(h,12),adaptive_max_pool1d(h,12)],1).flatten(1))
                diff=(expected-got(x)).abs().max().item()
            assert diff==0.,(ds,diff)
            print(ds,'parameter identity PASS; eval forward maximum absolute diff=',diff)
if __name__=='__main__':main()
