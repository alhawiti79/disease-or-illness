"""Run the numbered steps in order in one namespace. CS_WORKDIR is the working folder; downloads and
intermediate files go to $CS_WORKDIR/.cache, tables to $CS_WORKDIR/paper2. 11_residual_network.py needs torch
and is run on its own after step 09, 12_network_analysis.py after that."""
import glob, os, sys, pickle, warnings
import glob as _glob
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
os.makedirs(os.environ["CS_WORKDIR"] + "/.cache", exist_ok=True)
for f in sorted(_glob.glob(here + "/[01][0-9]_*.py")):
    if os.path.basename(f)[:2] in ("11", "12", "13"): continue
    print("==", os.path.basename(f), flush=True); exec(compile(open(f).read(), f, "exec"), globals())
