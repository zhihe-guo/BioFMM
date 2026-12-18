"""Cartesian FMM conventions, including all mixed derivatives through 2p.

M_alpha = sum q s**alpha/alpha!, L_beta multiplies t**beta.
Feature channels are passive tensor components during analytical translations.
"""
from __future__ import annotations
from functools import lru_cache
from math import factorial, comb
import itertools
import torch


@lru_cache(None)
def indices(p):
    return tuple(a for n in range(p + 1)
                 for a in itertools.product(range(n + 1), repeat=3) if sum(a) == n)


def multi_factorial(a):
    return factorial(a[0]) * factorial(a[1]) * factorial(a[2])


@lru_cache(None)
def derivative_terms(a,kernel_power=1):
    """Represent d^a(r^-kernel_power) as Cartesian monomials."""
    if sum(a) == 0:
        return (((0, 0, 0), kernel_power, 1),)
    axis = next(k for k in range(3) if a[k])
    prev = list(a); prev[axis] -= 1
    out = {}
    for power, den, c in derivative_terms(tuple(prev),kernel_power):
        if power[axis]:
            pp = list(power); pp[axis] -= 1
            key = (tuple(pp), den)
            out[key] = out.get(key, 0) + c * power[axis]
        pp = list(power); pp[axis] += 1
        key = (tuple(pp), den + 2)
        out[key] = out.get(key, 0) - c * den
    return tuple((pp, den, c) for (pp, den), c in out.items() if c)


def monomials(x, p, divided=False):
    # Repeated products avoid PowBackward's 0 * 0**(-1) at exponent 0/1
    # when a force loss takes a second derivative at a zero offset.
    powers=[]
    for k in range(3):
        pp=[torch.ones_like(x[...,k])]
        for n in range(1,p+1):pp.append(pp[-1]*x[...,k])
        powers.append(pp)
    y=torch.stack([powers[0][a[0]]*powers[1][a[1]]*powers[2][a[2]]
                   for a in indices(p)],-1)
    if divided:
        ff = x.new_tensor([multi_factorial(a) for a in indices(p)])
        y = y / ff
    return y


class Taylor:
    def __init__(self, p=3,kernel_power=1,packed_derivatives=True):
        if p < 0 or p > 5:
            raise ValueError("Prototype supports 0 <= p <= 5")
        if kernel_power<1 or int(kernel_power)!=kernel_power:raise ValueError('Positive integer kernel power required')
        self.p = p;self.kernel_power=int(kernel_power);self.packed_derivatives=packed_derivatives
        self.aa = indices(p)
        self.lookup = {a: k for k, a in enumerate(self.aa)}
        self.derivs = indices(2 * p)
        self.dlookup = {a: k for k, a in enumerate(self.derivs)}
        self.sums = [[self.dlookup[tuple(u + v for u, v in zip(a, b))]
                      for b in self.aa] for a in self.aa]
        pad=len(self.aa)
        self.upmap=[[self.lookup[tuple(u-v for u,v in zip(a,g))]
                     if all(v<=u for u,v in zip(a,g)) else pad
                     for g in self.aa] for a in self.aa]
        self.downmap=[[self.lookup[tuple(b[k]-g[k] for k in range(3))]
                       if all(g[k]<=b[k] for k in range(3)) else pad
                       for b in self.aa] for g in self.aa]
        self.downfactor=[[math_comb(b,g) if all(g[k]<=b[k] for k in range(3)) else 0
                          for b in self.aa] for g in self.aa]
        self.denominators=sorted({d for a in self.derivs for _,d,_ in derivative_terms(a,self.kernel_power)})
        denominator_lookup={d:i for i,d in enumerate(self.denominators)}
        self.packed_terms=[(i,pp,denominator_lookup[den],c) for i,a in enumerate(self.derivs)
                           for pp,den,c in derivative_terms(a,self.kernel_power)]

    def p2m(self, x, q, center):
        return monomials(x - center, self.p, divided=True).T @ q

    def m2m_matrix(self, delta):
        basis = monomials(delta, self.p, divided=True)
        padded=torch.cat([basis,basis[...,:1]*0],-1)
        return padded[...,torch.tensor(self.upmap,device=delta.device)]

    def m2m(self, m, delta):
        return self.m2m_matrix(delta) @ m

    def derivative_values(self, delta):
        r = delta.square().sum(-1).sqrt()
        if bool((r.detach() <= 0).any()):
            raise ValueError("M2L centers coincide")
        powers=[]
        for k in range(3):
            pp=[torch.ones_like(delta[...,k])]
            for n in range(1,2*self.p+1):pp.append(pp[-1]*delta[...,k])
            powers.append(torch.stack(pp,-1))
        if self.packed_derivatives:
            terms=self.packed_terms
            powers_r=r[...,None].pow(-delta.new_tensor(self.denominators))
            gather=lambda values:torch.tensor(values,device=delta.device,dtype=torch.long)
            pp=[gather([term[1][k] for term in terms]) for k in range(3)]
            den=gather([term[2] for term in terms]);ids=gather([term[0] for term in terms])
            coefficients=delta.new_tensor([term[3] for term in terms])
            values=coefficients*powers[0][...,pp[0]]*powers[1][...,pp[1]]*powers[2][...,pp[2]]*powers_r[...,den]
            return delta.new_zeros((*delta.shape[:-1],len(self.derivs))).index_add(-1,ids,values)
        rp = {d: r ** (-d) for d in self.denominators}
        result = []
        for a in self.derivs:
            vals = [c * powers[0][..., pp[0]] * powers[1][..., pp[1]] *
                    powers[2][..., pp[2]] * rp[den]
                    for pp, den, c in derivative_terms(a,self.kernel_power)]
            result.append(sum(vals))
        return torch.stack(result, -1)

    def m2l_matrix(self, delta):
        vals = self.derivative_values(delta)
        lookup = torch.tensor(self.sums, device=delta.device)
        # Kernel matrix indexed (source alpha, target beta).
        factors = delta.new_tensor([
            [(-1) ** sum(a) / multi_factorial(b) for b in self.aa] for a in self.aa])
        return vals[..., lookup] * factors

    def m2l(self, m, delta):
        return self.m2l_matrix(delta).transpose(-1, -2) @ m

    def l2l_matrix(self,delta):
        basis = monomials(delta, self.p)
        padded=torch.cat([basis,basis[...,:1]*0],-1)
        return padded[...,torch.tensor(self.downmap,device=delta.device)]*delta.new_tensor(self.downfactor)

    def l2l(self, local, delta):
        return self.l2l_matrix(delta) @ local

    def l2p(self, local, x, center):
        return monomials(x - center, self.p) @ local


def math_comb(b,g):
    return comb(b[0],g[0])*comb(b[1],g[1])*comb(b[2],g[2])
