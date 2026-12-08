# DAP-PARM candidate 1

Status on 2026-10-04: **dev10 not run — CUDA preflight failed**.

Preflight with the repository's `genarm` environment returned:

```text
UserWarning: Can't initialize NVML
{'cuda_available': False, 'device_count': 0}
```

No checkpoint, generation, evaluator score, HV, MIP, confidence interval, or PASS/FAIL result exists for this candidate. The method/configuration was frozen before observing a candidate reward result. Continue with the matched PARM and DAP commands in the parent `README.md` only on a CUDA-capable host. Do not create `dev50` unless both evaluators pass the locked `dev10` gate.
