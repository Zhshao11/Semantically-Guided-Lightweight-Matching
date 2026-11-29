import torch
import torch.nn.functional as F
from sglm.t02.model import LocalCorrelation
from sglm.heatmap_supervision import read_packet, soft_target, packet_losses
from sglm.model import sample_windows


def make_packet():
    torch.manual_seed(17)
    optical=torch.randn(1,16,128,128);sar=torch.randn_like(optical)
    source=torch.tensor([[3.5,3.5],[127.5,127.5],[251.5,251.5]])
    centers=source.clone(); mask=torch.ones(1,256,256,dtype=torch.bool)
    q,_,sv=sample_windows(optical,source,0,mask);k,delta,valid=sample_windows(sar,centers,3,mask)
    packet=dict(q=q[:,0],k=k,delta=delta,valid=valid,safe=sv[:,0]&valid.any(-1),centers=centers,
                positions=centers[:,None]+2*delta,truth=centers+torch.tensor([.3,-.4]),coordinate=torch.ones(3,dtype=torch.bool),distribution=torch.ones(3,dtype=torch.bool))
    return packet,optical,sar,source,centers,mask


def test_training_readout_exactly_original():
    p,o,s,src,c,m=make_packet();local=LocalCorrelation()
    reference=local(o,s,src,c,m,m);new=read_packet(local,p)
    assert torch.equal(reference['target'],new['target'])
    assert torch.equal(reference['heatmap'],new['heatmap'])


def test_soft_target_continuous_valid_and_ignore():
    p,*_=make_packet();p['distribution'][2]=False
    q=soft_target(p['positions'],p['truth'],p['valid'],p['distribution'],2.)
    assert torch.allclose(q[:2].sum(-1),torch.ones(2))
    assert (q[~p['valid']]==0).all() and (q[2]==0).all()
    # Fractional truth produces asymmetric soft mass, not a unique snapped class.
    assert int((q[1]>.01).sum())>1
    assert q[1,25]>q[1,23]


def test_original_coordinate_loss_and_finite_KL_gradient_at_boundary():
    p,*_=make_packet();local=LocalCorrelation();r=read_packet(local,p)
    c,k,_=packet_losses(r,p,2.)
    assert torch.equal(c,F.smooth_l1_loss(r['target'].float(),p['truth']))
    (c+k).backward()
    assert torch.isfinite(k) and k>=0
    assert all(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum()>0 for x in local.parameters())


def test_cancelled_coordinate_error_still_penalizes_wrong_distribution():
    positions=torch.tensor([[[-2.,0.],[0.,0.],[2.,0.]]]);truth=torch.zeros(1,2);valid=torch.ones(1,3,dtype=torch.bool);hit=torch.ones(1,dtype=torch.bool)
    q=soft_target(positions,truth,valid,hit,.5)
    diffuse=torch.tensor([[.49,.02,.49]],requires_grad=True)
    assert torch.allclose((diffuse[...,None]*positions).sum(1),truth)
    assert float(F.kl_div(diffuse.log(),q,reduction='batchmean').detach())>3


def test_unreachable_truth_has_no_distribution_target_or_edge_clamp():
    p,*_=make_packet();p['truth'][:]=1000;p['distribution'][:]=False;p['coordinate'][:]=False
    r=read_packet(LocalCorrelation(),p);c,k,q=packet_losses(r,p,2.)
    assert c==0 and k==0 and (q==0).all()


def test_no_supervision_has_connected_zero_gradient():
    p,*_=make_packet();p['coordinate'][:]=False;p['distribution'][:]=False;local=LocalCorrelation()
    c,k,_=packet_losses(read_packet(local,p),p,2.);(c+k).backward()
    assert all(x.grad is not None and (x.grad==0).all() for x in local.parameters())
