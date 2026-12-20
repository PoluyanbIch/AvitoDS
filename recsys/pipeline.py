"""Reproduce the local solution, from temporal splits to two validated answer files."""
import argparse
from pathlib import Path
import subprocess
import sys

from .baseline import read_json, log
from .validation import ROOT

STEPS = {
    'validation': ('validation',),
    'baseline': ('baseline',),
    'candidates': ('candidates','--memory-limit','2500MB'),
    'full': ('candidates','--full-development','--memory-limit','2500MB'),
    'favorites': ('favorite_candidates','--trial'),
    'ranking': ('ranking','--memory-limit','2500MB'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',choices=STEPS,default='validation')
    parser.add_argument('--stop',choices=STEPS,default='ranking')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    steps = list(STEPS)
    first,last = steps.index(args.start),steps.index(args.stop)
    if first>last:
        parser.error('Invalid stage order')
    for stage in steps[first:last+1]:
        module,*flags = STEPS[stage]
        if args.resume:
            flags.append('--resume')
        log(f'Running {stage}')
        subprocess.run([sys.executable,'-m','recsys.'+module,*flags],cwd=ROOT,check=True)
        if stage=='candidates':
            subprocess.run([sys.executable,'-m','recsys.check_candidates'],cwd=ROOT,check=True)
        if stage=='ranking':
            from .rank_report import render
            render()


if __name__=='__main__':
    main()
