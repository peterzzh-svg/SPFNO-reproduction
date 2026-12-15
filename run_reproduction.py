"""Create the reporting environment and reproduce the paper's numerical reports."""
from pathlib import Path
import argparse,hashlib,os,subprocess,sys,venv

def main():
    root=Path(__file__).resolve().parent
    if sys.version_info<(3,11):raise SystemExit('Python 3.11 or newer is required.')
    if any(x in sys.argv[1:] for x in ['-h','--help']):
        print('Usage: python run_reproduction.py --assets-dir PATH [--out PATH] [--full-hash]')
        print('Installs the pinned reporting requirements in .venv-reproduce, then recomputes paper tables and figures from retained predictions. This does not retrain models.')
        return
    probe=argparse.ArgumentParser(add_help=False)
    probe.add_argument('--assets-dir',default=os.environ.get('SPFNO_ASSETS_DIR'))
    options,_=probe.parse_known_args()
    if not options.assets_dir or not (Path(options.assets_dir)/'manifest.json').is_file():
        raise SystemExit('Extract the five asset ZIPs into SPFNO_assets, then pass --assets-dir PATH containing manifest.json. See configs/assets.json for download availability.')
    env=root/'.venv-reproduce'
    python=env/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
    req=root/'requirements.txt';stamp=env/'.requirements.sha256'
    expected=hashlib.sha256(req.read_bytes()).hexdigest()
    if not python.is_file():venv.EnvBuilder(with_pip=True).create(env)
    if not stamp.is_file() or stamp.read_text(encoding='utf-8')!=expected:
        subprocess.run([str(python),'-m','pip','install','--disable-pip-version-check','-r',str(req)],check=True)
        subprocess.run([str(python),'-m','pip','check'],check=True)
        stamp.write_text(expected,encoding='utf-8')
    subprocess.run([str(python),str(root/'reproduce.py'),'--mode','paper','--all',*sys.argv[1:]],check=True)

if __name__=='__main__':main()
