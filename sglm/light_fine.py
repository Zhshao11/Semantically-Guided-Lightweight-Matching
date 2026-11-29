"""Fixed-window lightweight fine matcher; source coordinates/candidates unchanged."""
import torch
from torch import nn
import torch.nn.functional as F
from .model import sample_windows
from .t02.model import LocalCorrelation
from .t05 import UniformB0


class TokenAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Linear(16,16)
        self.last=nn.Linear(16,16)
        nn.init.zeros_(self.last.weight);nn.init.zeros_(self.last.bias)

    def forward(self,x):
        return x+self.last(F.relu(self.first(x))).float()


class LightFine(LocalCorrelation):
    def __init__(self,group):
        super().__init__(radius=3)
        if group not in ['adapter_A','complete']:raise ValueError(group)
        self.group=group
        self.optical_adapter=TokenAdapter();self.sar_adapter=TokenAdapter()
        if group=='complete':
            self.context=nn.Sequential(nn.Linear(9*16+9,32),nn.ReLU(),nn.Linear(32,32))
            nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
            self.cost=nn.Sequential(nn.Linear(128,32),nn.ReLU(),nn.Linear(32,1))
            nn.init.zeros_(self.cost[-1].weight);nn.init.zeros_(self.cost[-1].bias)
            self.residual=nn.Linear(32,9)
            nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)
            with torch.no_grad():self.residual.bias[4]=4.
        self.register_buffer('residual_delta',torch.tensor([[x,y] for y in [-1.,0.,1.] for x in [-1.,0.,1.]]),persistent=False)

    def tokens(self,optical_fine,sar_fine,source,centers,optical_mask,sar_mask):
        radius=1 if self.group=='complete' else 0
        q,_,qvalid=sample_windows(optical_fine.float(),source.float(),radius,optical_mask)
        k,delta,kvalid=sample_windows(sar_fine.float(),centers.float(),3,sar_mask)
        return dict(q=q,qvalid=qvalid,k=k,kvalid=kvalid,delta=delta,centers=centers)

    def from_tokens(self,packet):
        qtokens=packet['q'];ktokens=packet['k'];qvalid=packet['qvalid'];valid=packet['kvalid'];centers=packet['centers'];delta=packet['delta']
        n=len(centers);center=4 if self.group=='complete' else 0
        if not n:return dict(target=centers,heatmap=centers.new_empty((0,49)),valid=torch.empty(0,dtype=torch.bool,device=centers.device),residual_xy=centers,peak_index=torch.empty(0,dtype=torch.long,device=centers.device))
        safe=valid.any(-1)&qvalid[:,center]
        oq=self.optical_adapter(qtokens)*qvalid[...,None];sk=self.sar_adapter(ktokens)*valid[...,None]
        qraw=self.project(oq[:,center]).float();kraw=self.project(sk).float()
        if self.group=='complete':
            context=torch.cat([oq.flatten(1),qvalid.float()],-1)
            qraw=qraw+self.context(context).float()
        q=F.normalize(qraw.float(),dim=-1);k=F.normalize(kraw.float(),dim=-1)
        logits=(q[:,None]*k).sum(-1)/self.log_temperature.exp().clamp(.02,.5)
        hidden=None
        if self.group=='complete':
            qrepeat=q[:,None].expand_as(k)
            hidden=self.cost[1](self.cost[0](torch.cat([qrepeat,k,qrepeat*k,(qrepeat-k).abs()],-1)))
            logits=logits+self.cost[2](hidden).squeeze(-1).float()
        fallback=valid.clone();fallback[~safe,24]=True
        heatmap=logits.masked_fill(~fallback,-torch.inf).softmax(-1)
        if self.group=='adapter_A':
            return dict(target=centers+2*(heatmap@delta),heatmap=heatmap,valid=safe)
        peak=heatmap.argmax(-1)
        onehot=F.one_hot(peak,49).float()
        # Same hard location in train/eval. Straight-through softmax supplies coordinate gradients.
        selection=onehot+(heatmap-heatmap.detach()) if self.training else onehot
        positions=centers[:,None]+2*delta[None]
        selected=(selection[:,:,None]*positions).sum(1)
        feature=(selection[:,:,None]*hidden.float()).sum(1)
        row,col=peak//7,peak%7
        neighbors=peak[:,None]+(self.residual_delta[:,1]*7+self.residual_delta[:,0]).long()[None]
        nr=row[:,None]+self.residual_delta[:,1].long()[None];nc=col[:,None]+self.residual_delta[:,0].long()[None]
        neighbor_valid=(nr>=0)&(nr<7)&(nc>=0)&(nc<7)&fallback.gather(1,neighbors.clamp(0,48))
        rp=self.residual(feature).float().masked_fill(~neighbor_valid,-torch.inf).softmax(-1)
        # Half the displacement to valid neighbors: <=1 original px per axis and in
        # the convex hull of original valid positions; target search is never expanded.
        offset=rp@self.residual_delta
        target=selected+offset
        return dict(target=target,heatmap=heatmap,valid=safe,peak_index=peak,residual_xy=offset)

    def forward(self,optical_fine,sar_fine,source_xy,target_centers,optical_mask=None,sar_mask=None):
        return self.from_tokens(self.tokens(optical_fine,sar_fine,source_xy,target_centers,optical_mask,sar_mask))


def build_fine_model(config,state,group,device='cuda'):
    if group not in ['original','adapter_A','complete']:raise ValueError(group)
    model=UniformB0(config,k=256).to(device)
    if group!='original':model.local=LightFine(group).to(device)
    missing=model.load_state_dict(state,strict=False)
    assert not missing.unexpected_keys and all(key.startswith('local.') for key in missing.missing_keys)
    if group=='original':assert not missing.missing_keys
    return model.eval()


def original_tokens(output,index,source,centers,masks):
    q,_,qvalid=sample_windows(output['optical_fine'][index:index+1].float(),source.float(),0,masks[0][index:index+1])
    k,delta,kvalid=sample_windows(output['sar_fine'][index:index+1].float(),centers.float(),3,masks[1][index:index+1])
    return dict(q=q,qvalid=qvalid,k=k,kvalid=kvalid,delta=delta,centers=centers)


def read_original_tokens(local,packet):
    q=F.normalize(local.project(packet['q'][:,0]).float(),dim=-1);k=F.normalize(local.project(packet['k']).float(),dim=-1)
    safe=packet['qvalid'][:,0]&packet['kvalid'].any(-1)
    fallback=packet['kvalid'].clone();fallback[~safe,24]=True
    logits=(q[:,None]*k).sum(-1)/local.log_temperature.exp().clamp(.02,.5)
    heatmap=logits.masked_fill(~fallback,-torch.inf).softmax(-1)
    return dict(target=packet['centers']+2*(heatmap@packet['delta']),heatmap=heatmap,valid=safe)
