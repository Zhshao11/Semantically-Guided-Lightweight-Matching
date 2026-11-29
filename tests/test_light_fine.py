import numpy as np
import torch
from sglm.light_fine import LightFine,TokenAdapter,build_fine_model
from sglm.t02.model import LocalCorrelation
from sglm.window_oracle import inside_convex_support
from sglm.model import sample_windows


def inputs():
    torch.manual_seed(33)
    o=torch.randn(1,16,128,128);s=torch.randn_like(o)
    source=torch.tensor([[3.5,3.5],[127.5,127.5],[251.5,251.5]])
    center=source.clone();mask=torch.ones(1,256,256,dtype=torch.bool)
    return o,s,source,center,mask,mask.clone()


def test_adapter_identity_and_A_coordinate_regression():
    args=inputs();base=LocalCorrelation();adapter=LightFine('adapter_A');adapter.load_state_dict(base.state_dict(),strict=False)
    old=base(*args);new=adapter(*args)
    assert torch.equal(old['target'],new['target']) and torch.equal(old['heatmap'],new['heatmap'])
    assert torch.equal(old['valid'],new['valid'])


def test_complete_source_fixed_window_valid_and_residual_bounded():
    args=inputs();model=LightFine('complete');before=args[2].clone();out=model(*args)
    packet=model.tokens(*args);positions=args[3][:,None]+2*packet['delta'][None]
    assert torch.equal(args[2],before) and out['heatmap'].shape==(3,49)
    assert torch.isfinite(out['target']).all() and (out['residual_xy'].abs()<=1+1e-6).all()
    assert (out['heatmap'][~packet['kvalid']]==0).all()
    for xy,pos,valid in zip(out['target'].detach().numpy(),positions.numpy(),packet['kvalid'].numpy()):assert inside_convex_support(xy,pos[valid],1e-5)


def test_no_window_expansion_with_nonrectangular_mask():
    args=list(inputs());args[5][:,124:132,128:132]=False
    model=LightFine('complete');out=model(*args);packet=model.tokens(*args)
    positions=args[3][:,None]+2*packet['delta'][None]
    for i in range(len(out['target'])):
        if out['valid'][i]:assert inside_convex_support(out['target'][i].detach().numpy(),positions[i].numpy()[packet['kvalid'][i].numpy()],1e-5)


def test_hard_training_forward_matches_inference_and_gradients_learn():
    args=inputs();model=LightFine('complete');opt=torch.optim.AdamW(model.parameters(),lr=.001)
    model.train();training=model(*args);model.eval();inference=model(*args)
    assert torch.equal(training['target'],inference['target'])
    model.train()
    for _ in range(4):
        opt.zero_grad();out=model(*args);loss=(out['target']-(args[3]+torch.tensor([.7,-.2]))).square().mean();loss.backward();opt.step()
    for name,module in [('optical',model.optical_adapter),('SAR',model.sar_adapter),('context',model.context),('cost',model.cost),('residual',model.residual)]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()),name
        assert sum(float(p.grad.abs().sum()) for p in module.parameters())>0,name


def test_invalid_windows_and_empty_keep_original_validity():
    args=list(inputs());args[5][:]=False
    for group in ['adapter_A','complete']:
        m=LightFine(group);out=m(*args)
        assert not out['valid'].any() and torch.isfinite(out['target']).all()
        args0=[args[0],args[1],args[2][:0],args[3][:0],args[4],args[5]]
        empty=m(*args0);assert empty['target'].shape==(0,2) and empty['heatmap'].shape==(0,49)


def test_straight_through_does_not_enter_inference():
    args=inputs();m=LightFine('complete').eval();result=m(*args)
    packet=m.tokens(*args);peak=result['peak_index'];point=args[3]+2*packet['delta'][peak]
    assert torch.allclose(result['target'],point+result['residual_xy'])
    assert torch.equal(result['valid'],packet['qvalid'][:,4]&packet['kvalid'].any(-1))


def test_known_target_peak_xy_direction_and_input_pixel_units():
    model=LightFine('complete').eval()
    with torch.no_grad():
        model.project.weight.zero_();model.project.weight[:16].copy_(torch.eye(16))
    yy,xx=torch.meshgrid(torch.arange(-3,4),torch.arange(-3,4),indexing='ij')
    delta=torch.stack([xx,yy],-1).reshape(49,2).float()
    for peak,expected_offset in [(10,[0.,-4.]),(26,[4.,0.])]:
        q=torch.zeros(1,9,16);q[:,:,0]=1
        k=torch.zeros(1,49,16);k[:,:,1]=1;k[:,peak]=0;k[:,peak,0]=1
        center=torch.tensor([[127.5,95.5]])
        packet=dict(q=q,k=k,qvalid=torch.ones(1,9,dtype=torch.bool),kvalid=torch.ones(1,49,dtype=torch.bool),delta=delta,centers=center)
        result=model.from_tokens(packet)
        assert int(result['peak_index'][0])==peak
        assert torch.allclose(result['target'],center+torch.tensor(expected_offset),atol=1e-6)
