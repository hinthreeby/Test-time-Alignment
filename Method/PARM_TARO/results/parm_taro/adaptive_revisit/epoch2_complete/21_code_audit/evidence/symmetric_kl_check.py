# CPU numpy check (no model): offline training feature vs online serving feature for "symmetric_kl"
import numpy as np
rng=np.random.default_rng(0)
for t in range(3):
    V=2000; a=rng.normal(size=V)*3; b=a+rng.normal(size=V)*1.5
    la=a-np.logaddexp.reduce(a); lb=b-np.logaddexp.reduce(b)
    m=.5*la+.5*lb; lm=m-np.logaddexp.reduce(m)           # static fusion w=0.5
    p,q=np.exp(la),np.exp(lb)
    offline=(p*(la-lm)).sum()+(q*(lb-lm)).sum()          # controlled_diagnostics._cached_feature: kl_w_to_static(w=0)+kl_w_to_static(w=1)
    online=.5*((p*(la-lb)).sum()+(q*(lb-la)).sum())      # feature_extraction.compute_prompt_features: 0.5*(KL(p||q)+KL(q||p))
    logZ=np.log(np.exp(.5*la+.5*lb).sum())
    print(f"offline={offline:.5f} online={online:.5f} offline-online={offline-online:.5f} 2*logZ={2*logZ:.5f}")
