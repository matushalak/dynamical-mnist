"""Offline maximin line-packing reproduction; not needed for data generation.

Requires SciPy: pip install scipy
Run: python scripts/optimize_rotations.py --output rotation-design.json
Each dimension uses 64 independent seeded SLSQP starts. The shipped runtime
constants are one numerical result; optimizer/library changes can yield an
isometric packing or a slightly different local solution. This is not a proof
of global optimality. No input vectors are copied from an external table.
"""
from pathlib import Path
import json
import time
import argparse
import numpy as np
from scipy.optimize import minimize

def optimize(dimension, starts=64):
    count=10
    i,j=np.triu_indices(count,1)
    def objective(v): return v[-1]
    objective_jac=np.zeros(count*dimension+1); objective_jac[-1]=1
    def equality(v): return (v[:-1].reshape(count,dimension)**2).sum(1)-1
    def equality_jac(v):
        result=np.zeros((count,count*dimension+1))
        for k in range(count): result[k,k*dimension:(k+1)*dimension]=2*v[k*dimension:(k+1)*dimension]
        return result
    def inequality(v):
        x=v[:-1].reshape(count,dimension)
        dot=np.sum(x[i]*x[j],axis=1)
        return np.r_[v[-1]-dot,v[-1]+dot]
    def inequality_jac(v):
        x=v[:-1].reshape(count,dimension)
        base=np.zeros((len(i),count*dimension+1))
        for k,(a,b) in enumerate(zip(i,j)):
            base[k,a*dimension:(a+1)*dimension]=x[b]
            base[k,b*dimension:(b+1)*dimension]=x[a]
        result=np.r_[-base,base];result[:,-1]=1
        return result
    constraints=[{'type':'eq','fun':equality,'jac':equality_jac},
                 {'type':'ineq','fun':inequality,'jac':inequality_jac}]
    best=None;attempts=[]
    for seed in range(starts):
        rng=np.random.default_rng(20261129+seed)
        x=rng.normal(size=(count,dimension));x/=np.linalg.norm(x,axis=1,keepdims=True)
        v=np.r_[x.ravel(),np.max(np.abs(x@x.T-np.eye(count)))+.01]
        result=minimize(objective,v,jac=lambda _:objective_jac,method='SLSQP',constraints=constraints,
                        options={'ftol':1e-12,'maxiter':1500})
        x=result.x[:-1].reshape(count,dimension)
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        coherence=float(np.max(np.abs(np.sum(x[i]*x[j],axis=1))))
        attempts.append({'seed':20261129+seed,'success':bool(result.success),'coherence':coherence,'iterations':result.nit})
        if best is None or coherence<best['coherence']:
            best={'vectors':x.tolist(),'coherence':coherence,'seed':20261129+seed}
            print('d',dimension,'start',seed,'best',coherence,'angle',np.degrees(np.arccos(coherence)),flush=True)
    best['attempts']=attempts
    best['minimum_line_angle_degrees']=float(np.degrees(np.arccos(best['coherence'])))
    return best

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--starts',type=int,default=64)
    parser.add_argument('--output',type=Path,default=Path('rotation-design.json'))
    args=parser.parse_args()
    if args.starts<1: parser.error('--starts must be positive')
    start=time.time()
    output={str(d):optimize(d,args.starts) for d in (3,4)}
    output['seconds']=time.time()-start
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print('Finished in',output['seconds'],flush=True)

if __name__=='__main__':
    main()
