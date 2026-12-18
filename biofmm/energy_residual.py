"""Energy-level residual with an unchanged MACE feature/energy backbone.

Sources start nonzero; only invariant energy coefficients start at zero. Frozen
backbone parameters still retain their coordinate derivatives for force learning.
"""
from __future__ import annotations

import copy
import torch
from torch import nn

from .angular_transport import EquivariantAngularTransport
from .reference import COULOMB,smoothstep5


class DirectPairOperator:
    def __init__(self,power=1,scale=COULOMB,switch=None):
        self.power=power;self.scale=scale;self.switch=switch
        self.chunk_size=None

    def _field(self,x,q,ii,jj,gate,transport):
        field=torch.zeros_like(q);step=self.chunk_size or max(1,len(ii))
        for start in range(0,len(ii),step):
            i=ii[start:start+step];j=jj[start:start+step];delta=x[i]-x[j];r=delta.square().sum(-1).sqrt()
            kernel=r.pow(-self.power)
            if self.switch is not None:kernel=kernel*smoothstep5((r-self.switch[0])/(self.switch[1]-self.switch[0]))
            if gate is None:sj=q[j];si=q[i]
            else:g=gate(r);sj=g*q[j];si=g*q[i]
            if transport is not None:sj=transport(sj[:,None,:],delta)[:,0,:];si=transport(si[:,None,:],-delta)[:,0,:]
            field=field.index_add(0,i,kernel[:,None]*sj).index_add(0,j,kernel[:,None]*si)
        return field*self.scale

    def energy_bilinears(self,x,q,tree=None,prepared=None):
        if q.shape!=(len(x),9):raise ValueError('Energy-only path requires passive0/1/2 sources')
        i,j=torch.triu_indices(len(x),len(x),1,device=x.device);step=self.chunk_size or max(1,len(i));energy=q.sum()*0+q.new_zeros(3)
        for start in range(0,len(i),step):
            a=i[start:start+step];b=j[start:start+step];r=(x[a]-x[b]).norm(dim=-1);kernel=r.pow(-self.power)
            if self.switch is not None:kernel=kernel*smoothstep5((r-self.switch[0])/(self.switch[1]-self.switch[0]))
            product=q[a]*q[b];v=torch.stack([product[:,0],product[:,1:4].sum(-1),product[:,4:9].sum(-1)],-1);energy=energy+(v*kernel[:,None]).sum(0)
        return energy*self.scale,{'nodes':0,'far_blocks':0,'near_blocks':0,'direct_pairs':len(i),'all_near_fastpath':True,'energy_only':True}

    def evaluate(self,x,q,tree=None,gate=None,return_stats=False,return_field=False,transport=None):
        if q.ndim==1:q=q[:,None]
        ii,jj=torch.triu_indices(len(x),len(x),1,device=x.device)
        field=self._field(x,q,ii,jj,gate,transport)
        result=field if return_field else .5*(q*field).sum()
        stats={'nodes':0,'far_blocks':0,'near_blocks':1,'direct_pairs':len(ii),'tree_id':'direct_pairs'}
        return (result,stats) if return_stats else result

    def evaluate_batched(self,x,q,ptr,gate=None,transport=None):
        indices=[]
        for lo,hi in zip(ptr[:-1],ptr[1:]):indices.append(torch.triu_indices(hi-lo,hi-lo,1,device=x.device)+lo)
        ii,jj=torch.cat(indices,-1);field=self._field(x,q,ii,jj,gate,transport)
        return field,{'nodes':0,'far_blocks':0,'near_blocks':len(ptr)-1,'direct_pairs':len(ii),'tree_id':'batched_direct_pairs','graphs':len(ptr)-1}


class OnSiteOperator:
    """Identity field: local quadratic capacity control with no pair messages."""
    def evaluate(self,x,q,tree=None,gate=None,return_stats=False,return_field=False,transport=None):
        if gate is not None or transport is not None:raise ValueError('On-site control uses passive sources')
        result=q if return_field else .5*q.square().sum()
        stats={'nodes':0,'far_blocks':0,'near_blocks':0,'direct_pairs':0,'tree_id':'on_site_local'}
        return (result,stats) if return_stats else result


class PairSource(nn.Module):
    def __init__(self,hidden_irreps,learned_modulation=True):
        super().__init__()
        with torch.serialization.safe_globals([slice]):from e3nn import o3
        self.to_source=o3.Linear(hidden_irreps,o3.Irreps('1x0e+1x1o+1x2e'))
        self.learned_modulation=learned_modulation
        if learned_modulation:
            self.radial=nn.Sequential(nn.Linear(2,8),nn.SiLU(),nn.Linear(8,3))
            self.angular=EquivariantAngularTransport()

    def gate(self,r):
        g=1+.05*torch.tanh(self.radial(torch.stack([torch.log1p(r),1/(1+r)],-1)))
        return torch.cat([g[:,0:1],g[:,1:2].expand(-1,3),g[:,2:3].expand(-1,5)],-1)


class EnergyResidualMACE(nn.Module):
    def __init__(self,backbone,hidden_irreps,powers=(1,),learned_modulation=True,switch=None):
        super().__init__()
        self.backbone=backbone
        self.hidden_dim=hidden_irreps.dim
        self.powers=tuple(powers);self.switch=switch
        self.sources=nn.ModuleList([PairSource(hidden_irreps,learned_modulation) for _ in powers])
        self.coefficients=nn.Parameter(torch.zeros((len(powers),3),dtype=torch.float64))
        self.register_buffer('scales',torch.ones((len(powers),3),dtype=torch.float64))
        self.operators=[DirectPairOperator(power=k,scale=COULOMB if learned_modulation else 1.,switch=switch) for k in powers]
        self.last_stats=[]
        self.energy_only_execution=False

    def _energy_only_components(self,data,tree,training):
        if len(data['ptr'])!=2:raise NotImplementedError('Energy-only pilot currently supports a single graph')
        out=self.backbone(data,training=training,compute_force=False);h=out['node_feats'][:,:self.hidden_dim];bilinears=[];stats=[];prepared=None;prepared_key=None
        for source,operator in zip(self.sources,self.operators):
            if source.learned_modulation:raise NotImplementedError('Energy-only pilot supports passive analytic kernels')
            q=source.to_source(h)
            if hasattr(operator,'prepare'):
                key=(operator.theta,operator.smooth_mac,operator.band,operator.pair_switch,operator.separation_width,getattr(operator,'exact_leaf_far',False),getattr(operator,'exact_max_level',None))
                if prepared is None or key!=prepared_key:prepared=operator.prepare(data['positions'],tree);prepared_key=key
            values,st=operator.energy_bilinears(data['positions'],q,tree,prepared=prepared)
            bilinears.append(values);stats.append(st)
        self.last_stats=stats;return out,torch.stack(bilinears)

    def components(self,data,tree=None,training=False):
        if len(data['ptr'])>2:return self._components_batched(data,tree,training)
        out=self.backbone(data,training=training,compute_force=False)
        h=out['node_feats'][:,:self.hidden_dim]
        bilinears=[];norms=[];stats=[];prepared=None;prepared_key=None
        for source,operator in zip(self.sources,self.operators):
            q=source.to_source(h)
            extra={}
            if hasattr(operator,'prepare'):
                key=(operator.theta,operator.smooth_mac,operator.band,operator.pair_switch,operator.separation_width,getattr(operator,'exact_leaf_far',False),getattr(operator,'exact_max_level',None))
                if prepared is None or key!=prepared_key:prepared=operator.prepare(data['positions'],tree);prepared_key=key
                extra['prepared']=prepared
            field,stat=operator.evaluate(data['positions'],q,tree,
                gate=source.gate if source.learned_modulation else None,
                transport=source.angular if source.learned_modulation else None,
                return_field=True,return_stats=True,**extra)
            rows=[];scale=[]
            for lo,hi in [(0,1),(1,4),(4,9)]:
                qq=q[:,lo:hi];ff=field[:,lo:hi]
                rows.append(.5*(qq*ff).sum())
                scale.append((qq.square().sum(-1).mean()*ff.square().sum(-1).mean()+1e-60).sqrt())
            bilinears.append(torch.stack(rows));norms.append(torch.stack(scale));stats.append(stat)
        self.last_stats=stats
        return out,torch.stack(bilinears),torch.stack(norms)

    def _components_batched(self,data,trees,training):
        out=self.backbone(data,training=training,compute_force=False);h=out['node_feats'][:,:self.hidden_dim]
        ptr=data['ptr'].detach().cpu().tolist();ng=len(ptr)-1;batch=data['batch'];counts=data['positions'].new_tensor([b-a for a,b in zip(ptr[:-1],ptr[1:])])
        bilinears=[];norms=[];stats=[];prepared=None;prepared_key=None;forest=None
        for source,operator in zip(self.sources,self.operators):
            q=source.to_source(h);gate=source.gate if source.learned_modulation else None;transport=source.angular if source.learned_modulation else None
            if hasattr(operator,'prepare_forest'):
                if trees is None or len(trees)!=ng:raise ValueError('One tree per disconnected graph is required')
                key=(operator.theta,operator.smooth_mac,operator.band,operator.pair_switch,operator.separation_width,getattr(operator,'exact_leaf_far',False),getattr(operator,'exact_max_level',None))
                if prepared is None or key!=prepared_key:
                    forest,prepared=operator.prepare_forest(data['positions'],trees,ptr);prepared_key=key
                field,stat=operator._evaluate_general(data['positions'],q,forest,gate,True,True,transport,prepared)
                stat['graphs']=ng
            elif hasattr(operator,'evaluate_batched'):
                field,stat=operator.evaluate_batched(data['positions'],q,ptr,gate,transport)
            else:field,stat=operator.evaluate(data['positions'],q,return_field=True,return_stats=True)
            rows=[];scales=[]
            for lo,hi in [(0,1),(1,4),(4,9)]:
                qq=q[:,lo:hi];ff=field[:,lo:hi]
                rows.append(q.new_zeros(ng).index_add(0,batch,.5*(qq*ff).sum(-1)))
                qn=q.new_zeros(ng).index_add(0,batch,qq.square().sum(-1))/counts
                fn=q.new_zeros(ng).index_add(0,batch,ff.square().sum(-1))/counts
                scales.append((qn*fn+1e-60).sqrt())
            bilinears.append(torch.stack(rows,-1));norms.append(torch.stack(scales,-1));stats.append(stat)
        self.last_stats=stats
        return out,torch.stack(bilinears,1),torch.stack(norms,1)

    def forward(self,data,tree=None,training=False,compute_force=True):
        x=data['positions']
        if compute_force and not x.requires_grad:raise ValueError('Enable coordinate gradients before graph/tree construction')
        if self.energy_only_execution:out,bilinears=self._energy_only_components(data,tree,training)
        else:out,bilinears,_=self.components(data,tree,training)
        weighted=self.coefficients*bilinears/self.scales
        residual=weighted.sum() if len(data['ptr'])==2 else weighted.sum((1,2))
        out['local_energy']=out['energy']
        out['residual_energy']=residual
        out['energy']=out['energy']+residual
        if compute_force:
            out['forces'],=torch.autograd.grad(-out['energy'].sum(),x,create_graph=training,retain_graph=training)
        out['biofmm_stats']=self.last_stats
        return out


class LocalQuadraticMACE(EnergyResidualMACE):
    def __init__(self,backbone,hidden_irreps,powers=(1,6),learned_modulation=False,switch=None):
        if learned_modulation:raise ValueError('Quadratic control requires analytic/passive sources')
        super().__init__(backbone,hidden_irreps,powers,False,switch)
        self.operators=[OnSiteOperator() for _ in powers]


class LocalInvariantResidualMACE(nn.Module):
    """Stronger local invariant head; 301 parameters for channels=16, width=6."""
    def __init__(self,backbone,channels):
        super().__init__();self.backbone=backbone;self.channels=channels;self.hidden_dim=channels*9
        self.register_buffer('scales',torch.ones(channels*3,dtype=torch.float64))
        self.head=nn.Sequential(nn.Linear(channels*3,6),nn.SiLU(),nn.Linear(6,1)).double()
        with torch.no_grad():self.head[-1].weight.zero_();self.head[-1].bias.zero_()

    def components(self,data,tree=None,training=False):
        out=self.backbone(data,training=training,compute_force=False)
        h=out['node_feats'][:,:self.hidden_dim];c=self.channels
        invariant=torch.cat([h[:,:c],h[:,c:4*c].reshape(-1,c,3).square().sum(-1),
                             h[:,4*c:9*c].reshape(-1,c,5).square().sum(-1)],-1)
        return out,invariant,(invariant.square().mean(0)+1e-60).sqrt()

    def forward(self,data,tree=None,training=False,compute_force=True):
        out,invariant,_=self.components(data,tree,training)
        per_atom=self.head(invariant/self.scales).squeeze(-1)
        residual=per_atom.sum() if len(data['ptr'])==2 else per_atom.new_zeros(len(data['ptr'])-1).index_add(0,data['batch'],per_atom)
        out['local_energy']=out['energy']
        out['residual_energy']=residual;out['energy']=out['energy']+residual;out['biofmm_stats']=[]
        if compute_force:
            out['forces'],=torch.autograd.grad(-out['energy'].sum(),data['positions'],create_graph=training,retain_graph=training)
        return out


def hidden_irreps(channels):
    with torch.serialization.safe_globals([slice]):from e3nn import o3
    return o3.Irreps(f'{channels}x0e+{channels}x1o+{channels}x2e')


def build_warm_model(checkpoint,arm,seed=1729,powers=(1,),learned_modulation=True,switch=None):
    from scripts.train_md22 import make_model
    from .mace_adapter import MACEBioFMM,InjectedProduct
    cfg=checkpoint['config'];channels=cfg['channels'];p=cfg['p']
    torch.manual_seed(seed)
    base=make_model(checkpoint['elements'],channels,p,'local')
    if checkpoint.get('stage2'):
        if cfg['arm']!='local':raise ValueError('Warm start must be a local checkpoint')
    elif cfg.get('variant')!='local':raise ValueError('Warm start must be a local checkpoint')
    base.load_state_dict(checkpoint['model_state_dict'],strict=True)
    local_parameters=dict(base.named_parameters())
    if arm=='local':return base,local_parameters
    irreps=hidden_irreps(channels)
    # Identical q/radial/CG source initialization for feature vs energy arms.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+10000)
        template=InjectedProduct(nn.Identity(),irreps,p=p).double()
    if arm=='feature':
        if tuple(powers)!=(1,) or not learned_modulation or switch is not None:
            raise ValueError('Feature control is the original unmasked learned kernel')
        model=MACEBioFMM(base,irreps,p=p).double();product=model.backbone.products[0]
        for name in ['to_source','from_field','radial','angular']:
            getattr(product,name).load_state_dict(copy.deepcopy(getattr(template,name).state_dict()))
        with torch.no_grad():product.gain.zero_()
        product.fmm=DirectPairOperator()
    elif arm in ['energy','local_quadratic']:
        cls=EnergyResidualMACE if arm=='energy' else LocalQuadraticMACE
        model=cls(base,irreps,powers,learned_modulation,switch).double()
        for index,source in enumerate(model.sources):
            if index==0 and learned_modulation:
                for name in ['to_source','radial','angular']:
                    getattr(source,name).load_state_dict(copy.deepcopy(getattr(template,name).state_dict()))
    elif arm=='local_mlp':
        if learned_modulation:raise ValueError('Local MLP control uses the analytic protocol')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+10000);model=LocalInvariantResidualMACE(base,channels).double()
    else:raise ValueError(arm)
    return model,local_parameters


