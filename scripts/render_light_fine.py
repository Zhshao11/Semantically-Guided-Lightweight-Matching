"""Fixed six examples, first fitting candidate; no outcome-based example selection."""
import json
from pathlib import Path
import numpy as np


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=json.loads(Path('configs/light_fine_v1.json').read_text());run=Path(p['run']);out=Path(p['report'])
    # Reuse the previous, already frozen example order, independent of current results.
    indices=[2,18,23,25,34,59]
    folder=run/'examples';folder.mkdir(exist_ok=True);records=[]
    cache=json.loads(Path(p['evaluation']['original_cache']).read_text())
    for index in indices:
        c=np.load(cache['pairs'][index]['path']);pred=np.load(run/'validation_predictions'/f'{index:04d}.npz');mask=c['frozen_fit_mask']
        if not mask.any():continue
        k=0;center=c['coarse_center'][mask][k];truth=c['nominal_truth'][mask][k];valid=c['window_token_valid'][mask][k].reshape(7,7)
        fig,axes=plt.subplots(1,4,figsize=(16,4),constrained_layout=True)
        for ax,group in zip(axes,['T05',*p['groups']]):
            heatmap=pred[group+'_heatmap'][k].reshape(7,7);xy=pred[group+'_target'][k];coord=(xy-center)/2+3;gt=(truth-center)/2+3
            ax.imshow(heatmap,vmin=0,vmax=max(float(pred[g+'_heatmap'][k].max()) for g in ['T05',*p['groups']]),cmap='viridis')
            ax.scatter(coord[0],coord[1],c='cyan',edgecolors='white',s=55,label='prediction')
            if -.5<=gt[0]<=6.5 and -.5<=gt[1]<=6.5:ax.scatter(gt[0],gt[1],c='red',marker='*',s=120,label='nominal GT')
            y,x=np.where(~valid);ax.scatter(x,y,c='red',marker='x',s=20)
            ax.set_title(group+'\nerror='+f'{np.linalg.norm(xy-truth):.3f}px');ax.set_xlim(-.5,6.5);ax.set_ylim(6.5,-.5)
        fig.suptitle(str(c['pair_id'])+f', first fit ID={pred["candidate_id"][k]}, same original target window')
        axes[0].legend(fontsize=8);file=folder/f'fine_case_{index:04d}.png';fig.savefig(file,dpi=150);plt.close(fig)
        records.append(dict(index=index,pair_id=str(c['pair_id']),candidate_id=int(pred['candidate_id'][k]),path=str(file),selection='first fitting candidate, fixed previous six pair order',GT_outside_display=bool(np.any(np.abs((truth-center)/2)>3.5))))
    (out/'visualization_manifest.json').write_text(json.dumps(dict(fixed_indices=indices,pairs=records,selection_before_current_results=True,no_outcome_selection=True),indent=2))


if __name__=='__main__':main()
