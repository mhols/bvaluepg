import contextlib
import io
import json
from unittest.mock import patch
import numpy as np
import scipy.sparse as sps
from polyagammapoisson import polyagammadensity as pgd

line = sps.diags([-np.ones(2), 2*np.ones(3), -np.ones(2)], [-1,0,1])
Q = (sps.kron(sps.eye(3),line)+sps.kron(line,sps.eye(3))).tocsc()
mu = np.linspace(-1,1,9)
n = np.arange(9)%3
results=[]
for w in [np.zeros(9), np.linspace(.1,2,9)]:
    A=Q.toarray()+np.diag(w)
    expected_mean=np.linalg.solve(A,Q@mu+n/2)
    expected_cov=np.linalg.inv(A)
    for method in ['a','b']:
        dim=9 if method=='a' else 18
        def draw(noise):
            model=pgd.PolyaGammaDensity2D(n=3,m=3,lam=12)
            model.set_prior_Gaussian(prior_mean=mu,prior_precision=Q,sparse=True)
            model.set_nobs(n)
            noises=[noise] if method=='a' else [noise[:9],noise[9:]]
            with patch.object(pgd,'sample_polya_gamma',return_value=w), patch.object(pgd.np.random,'poisson',return_value=np.zeros(9,dtype=int)), patch.object(pgd.np.random,'normal',side_effect=noises),contextlib.redirect_stdout(io.StringIO()):
                return next(model.sample_posterior(n_iter=1,initial_f=mu,sparse_method=method))
        mean=draw(np.zeros(dim))
        noise_map=np.column_stack([draw(z)-mean for z in np.eye(dim)])
        cov=noise_map@noise_map.T
        np.testing.assert_allclose(mean,expected_mean,atol=2e-12,rtol=0)
        np.testing.assert_allclose(cov,expected_cov,atol=2e-12,rtol=0)
        results.append(dict(method=method,weights='zero' if not w.any() else 'varying',mean_error=float(np.max(abs(mean-expected_mean))),covariance_error=float(np.max(abs(cov-expected_cov)))))
print(json.dumps(results,indent=2))
