# CAP-PARM-MATO V2

This is an independent copy of the earlier pipeline. The old folders are not
modified. V2 removes the learned token router and keeps standard PARM product
fusion at `w=1`.

At each update boundary:

1. MATO proposes a temporary preference vector from rewards on the actual prefix.
2. The decoder rolls out both fixed PARM (the user's original preference) and
   the MATO proposal for a short horizon.
3. The proposal is accepted only if its user-weighted proxy utility improves by
   the configured margin and neither objective falls beyond the tolerance.
4. Otherwise decoding falls back to fixed PARM.

“Pareto-safe” refers to the online one-hot PARM proxy, not a guarantee under the
independent Beaver evaluator. Final claims must still use `eval/eval_multi.py`.

No router checkpoint and no router training are required.

The default PARM adapter is the complete local PBLoRA export at
`results/.parm_cache/h0p5_s0p5`. Its initial `0.5/0.5` preference is not fixed:
V2 updates `pref_vec` for every requested preference during decoding.

## Smoke test: 10 prompts × 5 preferences

```bash
/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python \
  Method/CAP_PARM_MATO_V2/scripts/generate.py \
  --dataset-path dataset/parm_taro/test_prompt_only.json \
  --num-prompts 10 --max-new-tokens 128 \
  --alpha-grid --alpha-grid-points 5 \
  --dynamic-alpha --update-interval 16 \
  --lookahead-horizon 4 \
  --lookahead-utility-margin 0.01 \
  --lookahead-objective-tolerance 0.01 \
  --reward-normalization mean --prompt-format raw --load-in-4bit \
  --output-path results/cap_parm_mato_v2_10prompt.json
```

## Benchmark: 200 prompts × 5 preferences

Change `--num-prompts` to `200` and the output path to
`results/cap_parm_mato_v2_200prompt.json`. This produces 1000 records, because
HV needs a response at each of the five preferences for every prompt.
