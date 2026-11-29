"""Authoritative no-hook CPU uint8->affine timing; fresh process/model each round."""
import argparse,hashlib,json,os,subprocess,time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
from sglm.experiment_io import require_exclusive_gpu,write_csv


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--group',choices=['original','adapter_A','complete'],required=True)
    ap.add_argument('--stage',choices=['initial','baseline','trained'],required=True);ap.add_argument('--round',type=int,required=True);a=ap.parse_args()
    p=json.loads(Path('configs/light_fine_v1.json').read_text());spec=p['timing'];out=Path(p['report']);out.mkdir(parents=True,exist_ok=True)
    uuid=spec['gpu_uuid']
    def query(args):return subprocess.run(['nvidia-smi',*args],check=True,capture_output=True,text=True).stdout
    def guard():return require_exclusive_gpu(uuid,query(['--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader']),os.getpid(),query(['--query-gpu=uuid','--format=csv,noheader']).split())
    guard();os.environ['CUDA_VISIBLE_DEVICES']=uuid
    import numpy as np,torch,cv2
    from sglm.light_fine import build_fine_model
    from sglm.external_reference import cpu_input
    from sglm.t02.data import AffinePairs256
    from sglm.evaluation import estimate_from_correspondences
    torch.set_num_threads(4);torch.manual_seed(p['seed']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    path=p['checkpoint'] if a.stage!='trained' else str(Path(p['run'])/(a.group+'_last.pt'))
    saved=torch.load(path,map_location='cpu',weights_only=False);cfg=saved['config'];model=build_fine_model(cfg,saved['model'],a.group)
    assert not any(x.training or x._forward_hooks or x._forward_pre_hooks for x in model.modules())
    if a.stage=='trained':assert saved['epoch']==4 and saved['updates']==7912
    ds=AffinePairs256(a.root,p['evaluation']['plan'],split='val',preload=False)
    indices=json.loads(Path('reports/t05_frozen_v1/subsets.json').read_text())['timing_indices'];assert len(indices)==24
    inputs=[(i,cpu_input(ds[i])) for i in indices]
    @torch.inference_mode()
    def complete(data):
        args=[torch.from_numpy(data['optical'].copy()).permute(2,0,1)[None].float().cuda()/255,
              torch.from_numpy(data['sar'].copy())[None,None].float().cuda()/255,
              torch.from_numpy(data['optical_mask'])[None].cuda(),torch.from_numpy(data['sar_mask'])[None].cuda()]
        with torch.autocast('cuda',dtype=torch.bfloat16):pred=model.predict(*args)[0]
        arrays=[pred[k].float().cpu().numpy() for k in ['source','target','score']]
        fit=estimate_from_correspondences(*arrays,cfg['evaluation'],seed=p['evaluation']['seed'])
        return dict(refinements=pred['attempted_refinements'],matches=len(arrays[0]),fit_status=fit['status'])
    hardware=['--query-gpu=index,uuid,name,driver_version,memory.used,utilization.gpu,power.draw,clocks.sm','--format=csv,noheader'];before=query(hardware);records=[];hashes=[]
    for index,data in inputs:
        guard();h=hashlib.sha256()
        for k in ['optical','sar','optical_mask','sar_mask']:h.update(k.encode());h.update(data[k].tobytes())
        hashes.append(dict(index=index,pair_id=data['pair_id'],sha256=h.hexdigest()))
        for _ in range(spec['warmup_per_pair']):complete(data)
        for rep in range(spec['repeats_per_pair_per_round']):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter();work=complete(data);torch.cuda.synchronize();elapsed=1000*(time.perf_counter()-begin)
            records.append(dict(group=a.group,stage=a.stage,round=a.round,pair_index=index,pair_id=data['pair_id'],repeat=rep,latency_ms=elapsed,
                                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,**work))
        guard()
    stem=f'{a.stage}_{a.group}_round{a.round}';write_csv(out/(stem+'.csv'),records)
    summary=dict(group=a.group,stage=a.stage,round=a.round,median_ms=float(np.median([r['latency_ms'] for r in records])),
                 p90_ms=float(np.percentile([r['latency_ms'] for r in records],90)),peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in records),
                 peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in records),parameters=sum(x.numel() for x in model.parameters()),
                 local_parameters=sum(x.numel() for x in model.local.parameters()),pairs=24,runs=len(records),input_hashes=hashes,exclusive=True,no_hooks=True,no_feature_cache=True,
                 checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),gpu_uuid=uuid,torch=torch.__version__,opencv=cv2.__version__,opencv_threads=cv2.getNumThreads(),
                 protocol=spec,hardware_before=before,hardware_after=query(hardware),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/(stem+'.json')).write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k not in ['input_hashes','hardware_before','hardware_after','protocol']},indent=2),flush=True)


if __name__=='__main__':main()
