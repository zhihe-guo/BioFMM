"""Conservative analytic bounds for the implemented rectangular Taylor kernel.

These bound separated point-pair kernel remainders. A learned-model force
certificate additionally requires soft-weight/frame/source derivative bounds.
Floating evaluation is not an outward-rounded interval arithmetic certificate.
"""
from functools import lru_cache
import math
from .taylor import derivative_terms,indices,multi_factorial


@lru_cache(None)
def derivative_constant(power,order):
    """Frobenius tensor majorant C: ||D^order r^-power|| <= C/r^(power+order)."""
    if int(power)!=power or power<1 or int(order)!=order or order<0:raise ValueError('Invalid derivative order/power')
    squared=0
    for alpha in indices(order):
        if sum(alpha)!=order:continue
        terms=derivative_terms(alpha,power)
        assert all(den-sum(monomial)==power+order for monomial,den,_ in terms)
        coefficient=sum(abs(c) for _,_,c in terms)
        multiplicity=math.factorial(order)//multi_factorial(alpha)
        squared+=multiplicity*coefficient**2
    return math.nextafter(math.sqrt(squared),math.inf)


def rectangular_remainder_bound(power,p_source,p_target,a,b,d,derivative_order=0):
    """Bound for (I-S_p_source T_p_target) D^derivative_order K.

    a/b are support radii, d the center separation. Negative Taylor orders
    mean the zero polynomial (useful after differentiating a p=0 polynomial).
    """
    if min(a,b)<0 or not d>a+b:raise ValueError('Separated nonnegative supports required')
    if int(p_source)!=p_source or int(p_target)!=p_target:raise ValueError('Integer Taylor orders required')
    if derivative_order<0 or int(derivative_order)!=derivative_order:raise ValueError('Invalid derivative order')
    gap=d-a-b
    if min(p_source,p_target)<0:
        return derivative_constant(power,derivative_order)/gap**(power+derivative_order)
    k=p_source+1
    first=derivative_constant(power,k+derivative_order)*a**k/math.factorial(k)/gap**(power+k+derivative_order)
    k=p_target+1
    second=sum(a**j/math.factorial(j)*derivative_constant(power,j+k+derivative_order)*b**k/math.factorial(k)/(d-b)**(power+j+k+derivative_order) for j in range(p_source+1))
    return first+second


def symmetric_kernel_bound(power,p,a,b,d):
    return min(rectangular_remainder_bound(power,p,p,a,b,d),rectangular_remainder_bound(power,p,p,b,a,d))


def kernel_partial_bounds(power,p,a,b,d):
    """Independent s,t,R coordinate derivatives of the pair-kernel remainder."""
    return {
        'value':symmetric_kernel_bound(power,p,a,b,d),
        'source_offset_gradient':rectangular_remainder_bound(power,p-1,p,a,b,d,1),
        'target_offset_gradient':rectangular_remainder_bound(power,p,p-1,a,b,d,1),
        'center_displacement_gradient':rectangular_remainder_bound(power,p,p,a,b,d,1),
        'source_target_mixed_hessian':rectangular_remainder_bound(power,p-1,p-1,a,b,d,2),
    }


def learned_energy_force_bound(q_norm,q_coordinate_derivative_norm,operator_error_norm,operator_coordinate_derivative_error_norm):
    if min(q_norm,q_coordinate_derivative_norm,operator_error_norm,operator_coordinate_derivative_error_norm)<0:raise ValueError('Norms must be nonnegative')
    return {'energy':.5*q_norm**2*operator_error_norm,
            'force_coordinate':q_coordinate_derivative_norm*operator_error_norm*q_norm+.5*q_norm**2*operator_coordinate_derivative_error_norm}
