"""Fixed three-round fresh-process schedule, baseline and trained groups."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args()
    p=json.loads(Path('configs/light_fine_v1.json').read_text());out=Path(p['report']);run=Path(p['run'])
    assert json.loads((out/'evaluation_acceptance.json').read_text())['passed']
    if (out/'timing_completed.json').exists():raise FileExistsError('Preserve completed timing')
    order=[];rng=np.random.default_rng(p['seed']);methods=[('baseline','original'),*[('trained',g) for g in p['groups']]]
    for rd in range(1,4):
        for idx in rng.permutation(len(methods)):
            stage,group=methods[idx];order.append(dict(round=rd,stage=stage,group=group))
            with (run/'timing.log').open('a') as log:
                subprocess.run([sys.executable,'scripts/benchmark_light_fine.py','--root',a.root,'--stage',stage,'--group',group,'--round',str(rd)],stdout=log,stderr=subprocess.STDOUT,check=True)
            print('timed',rd,stage,group,flush=True)
    (out/'timing_completed.json').write_text(json.dumps(dict(passed=True,order=order,three_rounds=True,fresh_process_every_round=True),indent=2))


if __name__=='__main__':main()
