"""Run the installed local package, or add only this checkout's src directory."""
from pathlib import Path
import sys
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','8')
os.environ.setdefault('MKL_NUM_THREADS','8')
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from paper1.cli import main

if __name__=='__main__':raise SystemExit(main())
