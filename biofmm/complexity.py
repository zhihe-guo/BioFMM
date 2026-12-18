"""Scalar complexity certificates; no Torch, NumPy or numerical experiments.

These are sufficient geometric bounds, not measured cutoffs or a global FMM
complexity theorem. In particular, the converse (distance <= bound implies a
nonzero residual) is false.
"""
import math


def residual_near_reach(leaf_radius,*,band_low=.35,pair_switch_hi=7.,separation_width=.5):
    """Sufficient physical separation beyond which the near two-jet is zero.

    Assumes smooth MAC, uniformly bounded leaf enclosures, complementary
    traversal and valid partitions. At a leaf pair with radii <= r, acceptance
    is exactly one when d >= max(2*r/band_low, 2*r+hi+width). Triangle inequality
    then bounds physical pair separation by d+2*r for any residual leaf path.
    The envelope term is absent when pair_switch_hi is None.
    """
    values=[leaf_radius,band_low,separation_width]
    if pair_switch_hi is not None:values.append(pair_switch_hi)
    if any(not math.isfinite(float(v)) for v in values):raise ValueError('Finite constants required')
    if leaf_radius<0 or not 0<band_low<1 or separation_width<=0:raise ValueError('Invalid enclosure or smooth acceptance')
    distance=2*leaf_radius/band_low
    if pair_switch_hi is not None:
        if pair_switch_hi<0:raise ValueError('Nonnegative switch endpoint required')
        distance=max(distance,2*leaf_radius+pair_switch_hi+separation_width)
    return {'max_leaf_radius':float(leaf_radius),
            'full_acceptance_leaf_center_distance':distance,
            'sufficient_zero_near_atom_distance':distance+2*leaf_radius,
            'scope':'Sufficient bound on a declared smooth domain; not a sparsity count or measured interaction cutoff'}
