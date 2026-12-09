from pathlib import Path
import contextlib
import json
import time
import numpy as np
from scipy.special import expit
from polyagammapoisson.covariance_kernels import precision_matern
from polyagammapoisson.polyagammadensity import PolyaGammaDensity2D

repo=Path.cwd()
out=Path('/private/tmp/bvaluepg-synthetic-pilot-20261124')
out.mkdir(exist_ok=True)
with np.load(repo/'data/synthetic/bars_synthetic_catalog_truth.npz') as data:
    counts=data['counts'].copy()
    truth=data['lambda_true'].copy()
Q=precision_matern(n=64,m=64,rho=6,v2=4,boundary='symmetric')
mu=np.full(counts.size,-3.7)
regions=[truth.ravel()==.3]+[np.repeat(np.arange(64)==row,64)&np.tile((np.arange(64)>=14)&(np.arange(64)<50),64) for row in (24,32,40)]
names=['background','bar24','bar32','bar40','total','cell_background','cell_middle_bar']
means=[]
variances=[]
traces=[]
start=time.perf_counter()
with (out/'sampler.log').open('w') as log,contextlib.redirect_stdout(log):
    for chain,seed in enumerate((20261124,20261125)):
        model=PolyaGammaDensity2D(n=64,m=64,lam=12)
        model.set_prior_Gaussian(prior_mean=mu,prior_precision=Q,sparse=True)
        model.set_data(counts.ravel())
        mean=np.zeros(counts.size)
        M2=np.zeros(counts.size)
        trace=[]
        for kept,f in enumerate(model.sample_posterior(n_iter=1000,burn_in=200,initial_f=mu+(-1 if chain==0 else 1),random_seed=seed,sample_lam=False,sparse_method='a'),start=1):
            rate=12*expit(f)
            delta=rate-mean
            mean+=delta/kept
            M2+=delta*(rate-mean)
            trace.append([rate[r].sum() for r in regions]+[rate.sum(),rate[10*64+10],rate[32*64+32]])
        means.append(mean)
        variances.append(M2/(kept-1))
        traces.append(trace)
traces=np.asarray(traces)
# Classical split-Rhat: initial screen, not rank-normalized Rhat or ESS.
split=np.concatenate([traces[:,:400],traces[:,400:]],axis=0)
W=split.var(axis=1,ddof=1).mean(axis=0)
B=400*split.mean(axis=1).var(axis=0,ddof=1)
rhat=np.sqrt(((399/400)*W+B/400)/W)
mean=np.mean(means,axis=0)
# Pooled sample variance, including differences between chain means.
pooled_var=(sum(799*v for v in variances)+sum(800*(m-mean)**2 for m in means))/1599
summary=dict(status='pilot only; no ESS or rank-normalized Rhat',code_commit='fde00aa',n_iter=1000,burn_in=200,chains=2,seeds=[20261124,20261125],sparse_method='a',lam=12,rho=6,mu=-3.7,v2=4,boundary='symmetric',elapsed_seconds=time.perf_counter()-start,finite=bool(np.isfinite(mean).all() and np.isfinite(pooled_var).all()),rmse=float(np.sqrt(np.mean((mean-truth.ravel())**2))),classical_split_rhat=dict(zip(names,map(float,rhat))),chain_mean_totals=traces[:,:,4].mean(axis=1).tolist())
np.savez_compressed(out/'pilot_summary.npz',counts=counts,truth=truth,rate_mean=mean.reshape(64,64),rate_sd=np.sqrt(pooled_var).reshape(64,64),traces=traces,trace_names=names)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
