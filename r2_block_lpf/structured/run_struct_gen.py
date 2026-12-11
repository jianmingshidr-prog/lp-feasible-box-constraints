import numpy as np
FAMS=('fewrows','knapsack')

def generate(fam,m,n,seed):
    rng=np.random.default_rng([seed,n,m,FAMS.index(fam)])
    if fam=='fewrows':
        A=rng.uniform(0,1,(m,n)); xb=rng.uniform(0,1,n); b=A@xb; c=rng.uniform(-1,1,n)
    else:
        A=rng.uniform(1,10,(m,n)); c=A.mean(0)*rng.uniform(.5,1.5,n); b=.3*A.sum(1)
    return A,b,c,np.zeros(n),np.ones(n)

