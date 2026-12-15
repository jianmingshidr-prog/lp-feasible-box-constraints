"""Sufficient early exit for integral equality data and integral bounds."""
import numpy as np

def certificate(A,b,c,l,u,pi,v):
    # First reject the common case of a vertex that violates an equality.
    if not np.array_equal(A@v,b):
        return None
    # Establish exact row sums using integers in the exactly represented range.
    # A cheap sufficient bound is conservative. Other data continue as usual.
    if not all(np.isfinite(q).all() for q in (A,b,c,l,u,pi,v)):
        return None
    if not all(np.array_equal(q,np.trunc(q)) for q in (A,b,l,u)):
        return None
    if not np.all((v==l)|(v==u)):
        return None
    m,n=A.shape
    maximum=float(np.max(np.abs(A)))
    if maximum*float(np.max(np.abs(v)))*n > 2.0**50:
        return None
    # Choose a nearby dyadic multiplier. Every dot product below has exact
    # integer partial sums up to 2^50 before rescaling by a power of two.
    scale=2.0**30
    if np.max(np.abs(pi)) > 2.0**20:
        return None
    numer=np.rint(pi*scale)
    if maximum*float(np.max(np.abs(numer)))*m > 2.0**50:
        return None
    threshold=(A.T@numer)/scale
    # Avoid subtraction near ties. Fixed variables automatically pass.
    if np.any(((c>threshold)&(v!=u))|((c<threshold)&(v!=l))):
        return None
    return numer/scale
