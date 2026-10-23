"""Create a standalone CPU/validation environment from a prepared offline wheelhouse."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-python',type=Path,required=True)
    parser.add_argument('--prefix',type=Path,required=True)
    parser.add_argument('--wheelhouse',type=Path,required=True)
    args=parser.parse_args();prefix=args.prefix.expanduser().resolve();wheelhouse=args.wheelhouse.expanduser().resolve()
    if not wheelhouse.is_dir():raise ValueError('Prepared wheelhouse required')
    if prefix.exists():
        config=prefix/'pyvenv.cfg'
        if not config.exists() or 'include-system-site-packages = false' not in config.read_text():
            raise ValueError('Refusing to modify a non-isolated or unknown existing environment')
    else:subprocess.run([str(args.base_python),'-m','venv',str(prefix)],check=True)
    python=prefix/'bin/python'
    requirements=Path(__file__).with_name('runtime-requirements.lock')
    subprocess.run([str(python),'-m','pip','install','--disable-pip-version-check','--no-index','--require-hashes','--find-links',str(wheelhouse),'-r',str(requirements)],check=True)
    subprocess.run([str(python),'-m','pip','check'],check=True)
    print('RUNTIME_READY',python)


if __name__=='__main__':main()
