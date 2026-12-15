"""Run one archived baseline in an isolated, relocated runtime."""
from pathlib import Path
import argparse, os, sys, runpy
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--runtime',required=True);p.add_argument('--esp',required=True);p.add_argument('--task',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
source=Path(a.source).resolve();runtime=Path(a.runtime).resolve()
os.environ['BASELINE_ROOT']=str(runtime)
shared=Path(__file__).resolve().parent/'src/public_baselines/five_methods_200e_p15_20261027'
os.environ['SPFNO_BASELINE_SOURCE']=str(source)
os.environ['SPFNO_ESPSET_ZIP']=a.esp
sys.path[:0]=[str(source),str(shared),str(shared/'recipes'),str(shared/'review'),str(runtime/'vendor')]
import common
common.SOURCES['espset_zip']=a.esp
sys.argv=[str(source/'worker.py'),'--task',a.task]+(['--smoke'] if a.smoke else [])
runpy.run_path(str(source/'worker.py'),run_name='__main__')
