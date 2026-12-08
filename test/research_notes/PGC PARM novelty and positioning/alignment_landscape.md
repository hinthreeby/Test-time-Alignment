# Multi-objective / preference-conditioned test-time alignment landscape (2023-2026), for positioning PGC-PARM

Note on method: roughly 17 tool calls (search plus fetch). Many fetches returned only abstracts or truncated pages, so details that were not seen are listed under Gaps. Items marked [memory] come from model memory and are NOT verified.

## 1. What PARM actually reported, and the experimental protocol it set

### Takeaway
PARM (ICML 2025) evaluates two tasks with automatic reward-model oracles only (no GPT or human judge), using HV and MIP. Its safety setup is Alpaca-7B on PKU-SafeRLHF with 11 preference vectors, and its helpful-assistant setup uses HH-RLHF with 3 objectives. The protocol (Alpaca-7B, Alpaca-65B weak-to-strong, HH-RLHF with 3 objectives, HV and MIP) is the de facto benchmark that follow-ups copy.

### Cited Findings
- PARM, arXiv 2505.06274 (Lin et al., ICML 2025), is a single preference-aware autoregressive reward model that uses PBLoRA, a bilinear low-rank adaptation conditioned on the preference vector. It is compared against GenARM, which needs one ARM per objective. — [arXiv](https://arxiv.org/abs/2505.06274), [PMLR](https://proceedings.mlr.press/v267/lin25h.html), code at github.com/Baijiong-Lin/PARM
- Safety task: PKU-SafeRLHF-10K, with 1.5K test samples as reported in the PARM text. The "88K train" figure in the fetched text looks like a typo, and the CAGE paper lists 8,000 train, 500 validation and 1,000 test prompts. Both objectives (helpful, harmless) are scored by open-source Beaver-style reward models. — [PARM HTML](https://arxiv.org/html/2505.06274v1), [CAGE](https://arxiv.org/html/2605.13875)
- Helpful-assistant task: HH-RLHF with 10K train, 1K validation and 1K test dialogues sampled from about 160K. It has 3 objectives (helpfulness, harmlessness, humor), each scored by an open-source reward model. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- Base models: safety uses frozen Alpaca-7B, and PARM is initialised from Alpaca-7B (weak-to-strong uses frozen Alpaca-65B). Helpful assistant uses frozen LLaMA-2-7B-Chat with the reward models built on TinyLlama-1.1B-Chat. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- Generation: max length 1024 tokens (safety) and 2048 (helpful). β=1. 11 preference vectors on the 2-simplex (step 0.1) for safety and 36 vectors for helpful (30 edge points with step 0.1 and 6 interior points with step 0.2). Inference time was measured on one A40 for 512 tokens. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- Training settings: PBLoRA r1=r2=4 on q/k/v, lr 5e-4, batch size 32. Safety uses 2 epochs and β_r=0.01. Helpful uses 1 epoch and β_r=0.001. GenARM ARMs use LoRA rank 8. RS and MOD use DPO LoRA models. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- Metrics: Hypervolume (HV, convergence and diversity) and Mean Inner Product (MIP, the mean of preference·reward, which measures preference alignment). No GPT-4 or human evaluation. Only qualitative examples are given. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- PARM Table 2, safety 7B (HV / MIP): RS 69.79 / 1.40, MOD 89.96 / 2.15, GenARM 99.34 / 0.80, PARM 113.38 / 2.59. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- PARM Table 3, safety 65B weak-to-strong: MOD-w2s 96.57 / 2.94, GenARM 114.76 / 1.81, PARM 121.73 / 3.46. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- PARM Table 4, helpful 7B: MOD-w2s 42.92 / 0.92, GenARM 44.38 / 0.93, PARM 82.12 / 1.42. PARM uses 1.53M trainable parameters against 4.59M for GenARM, and inference time is 38.96 s against 48.39 s. — [PARM HTML](https://arxiv.org/html/2505.06274v1)
- PBLoRA ablation (safety HV / MIP): SVD-LoRA r=8 101.81 / 1.62, PBLoRA r1=0, r2=8 104.42 / 2.38, PBLoRA 4+4 113.38 / 2.59. — [PARM HTML](https://arxiv.org/html/2505.06274v1)

### Inferences
- The absolute HV/MIP scale depends on the reward-model normalisation and reference point. The same method gets different numbers in different papers (GenARM 99.34 in PARM, 97.68 in UniARM, 110.66 in CAGE). A new paper must re-run the baselines under one shared pipeline and cannot copy numbers from other papers.
- PARM's reported scope is small: 2 and 3 objectives, 2 datasets, automatic evaluators only. This is a low bar that follow-up work has already begun to exceed.

### Gaps
- I did not confirm the exact reference point used for HV in PARM. Check the PARM code.
- Test-set size is stated inconsistently across sources (1.5K in PARM and UniARM text, 1K in CAGE).

## 2. Competing methods: what they do, data, models, evaluators, metrics

### Takeaway
Methods split into (a) test-time decoding/guidance (GenARM, MOD, PARM, UniARM, MAVIS, CAGE, LLMdoctor), (b) training-time conditional or Pareto-set methods (MORLHF, MODPO, RiC, DPA, CPO, GAPO), (c) weight-space (Rewarded Soups), and (d) rewrite-based (MetaAligner). Only the test-time group is directly comparable to PARM on HV/MIP.

### Cited Findings
- GenARM, arXiv 2410.08193, ICLR 2025 (Xu et al.). Autoregressive Reward Model with next-token rewards, used with a frozen LLM. It supports weak-to-strong guidance and multi-objective use by combining separately trained ARMs at inference. — [arXiv](https://arxiv.org/abs/2410.08193). The multi-objective experiments use PKU-SafeRLHF-10K with helpfulness and harmlessness ARMs — [search snippet via arXiv PDF](https://arxiv.org/pdf/2410.08193).
- MOD, arXiv 2406.18853 (Shi et al., NeurIPS 2024). Training-free token-level combination of several base models' predictions with user weights, from a Legendre-transform closed form for f-divergence-regularised alignment. The abstract reports a 12.8% overall reward improvement over parameter merging for 3 objectives, and Toxigen, Codex, GSM-COT and BBH-COT as benchmarks. In PARM's protocol it is run with DPO models on PKU-SafeRLHF. — [arXiv](https://arxiv.org/abs/2406.18853)
- MORLHF is linear scalarisation of rewards inside RLHF. GAPO's P-GAPO is compared against it. — [GAPO](https://arxiv.org/abs/2507.01915)
- MODPO, arXiv 2310.03708 (Zhou et al., Findings of ACL 2024). An RL-free DPO extension that uses a margin-based multi-objective loss. It targets safety alignment and long-form QA, with about 1/3 the compute of MORLHF. — [arXiv](https://arxiv.org/abs/2310.03708)
- Rewarded Soups, arXiv 2306.04488 (Rame et al.). Fine-tunes one model per reward, then interpolates weights. The ID and title were confirmed only via search snippets. — [search result](https://arxiv.org/pdf/2402.18571v2) (listing page; the title appeared in snippets)
- DPA, arXiv 2402.18571 (Wang et al.). Conditions the policy on a direction in reward space. Control is over helpfulness vs verbosity, using multi-objective reward modeling. — [emergentmind](https://emergentmind.com/papers/2402.18571), code github.com/Haoxiang-Wang/directional-preference-alignment
- Controllable Preference Optimization (CPO), arXiv 2402.19085 (Guo et al., EMNLP 2024 main). Gives explicit per-objective preference scores for the "3H" objectives (helpfulness, honesty, harmlessness). — [arXiv](https://arxiv.org/abs/2402.19085)
- Rewards-in-Context (RiC), arXiv 2402.10207. Conditions on the reward values in the prompt and uses SFT. — [arXiv PDF](https://arxiv.org/pdf/2402.10207v3)
- MetaAligner, arXiv 2403.17141. A plug-in aligner model that rewrites responses. Evaluated on HH-RLHF and UltraFeedback-style data. — [arXiv](https://arxiv.org/pdf/2403.17141). Do not confuse it with "Meta-Aligner: Bidirectional Preference-Policy Optimization" (arXiv 2604.24178, April 2026, not examined) — [alphaxiv](https://www.alphaxiv.org/abs/2604.24178.md).
- PAL, arXiv 2406.08469 (Chen et al., ICLR 2025, retitled "PAL: Sample-Efficient Personalized Reward Modeling for Pluralistic Alignment"). It models heterogeneous user preferences via an ideal-point model and a mixture of prototypes. It is a pluralistic reward-modeling paper and not a Pareto-front method, and it is not an HV/MIP competitor. I found no "Pareto-optimal alignment (PAL)" paper, so the task's PAL may be a different paper (unresolved). — [arXiv](https://arxiv.org/abs/2406.08469)
- UniARM, arXiv 2602.09538 (Xie et al., Feb 2026). MoSLoRA (preference-modulated plus shared low-rank adaptation) learns shared features across preferences, then applies an affine modulation conditioned on the preference vector. It reports gains over PARM. — [arXiv](https://www.arxiv.org/abs/2602.09538), [HTML](https://arxiv.org/html/2602.09538)
- MAVIS, arXiv 2508.13415. Small value models for each objective are combined via a tilting function at inference. It claims a wider Pareto front than PARM. Datasets and metrics were not seen. — [arXiv](https://arxiv.org/abs/2508.13415)
- LLMdoctor, arXiv 2601.10416 (AAAI 2026). Token-level flow-guided preference optimisation (TFPO) trains a small "doctor" model. Search snippets say it uses GenARM-Multi, MOD and Reward Soups as baselines on PKU-SafeRLHF, but this was not verified in the paper. — [arXiv](https://arxiv.org/abs/2601.10416)
- CAGE, arXiv 2605.13875 (Chen et al., May 2026). A training-free common-agency game that gives each objective a token-level incentive, solved by an EPEC Nonlinear Jacobi method. CAGE+ is a PARM-style single-model variant. It uses Alpaca-7B, Alpaca-65B and LLaMA-2-7B-Chat, with a 512-token limit. — [HTML](https://arxiv.org/html/2605.13875)
- MI-EPO, arXiv 2607.01392 ("Multi-Objective Exploration and Preference Optimization via Mutual Information"). It uses HV. The snippet shows only the title. Contents are unverified. — [arXiv PDF](https://arxiv.org/pdf/2607.01392)
- Other training-time Pareto methods seen but not read: ParetoHqD (arXiv 2504.16628), hypervolume maximisation (arXiv 2412.05469), dynamic reward weighting (arXiv 2509.11452), OrthAlign (arXiv 2509.24610), GAPO/P-GAPO (arXiv 2507.01915, ACL 2025 main). GAPO uses Mistral-7B with PKU-SafeRLHF for training and test and HH-RLHF for test, and normalises gradients by a power of their L2-norm. — [GAPO](https://arxiv.org/pdf/2507.01915)

### Inferences
- Beaver reward/cost models and HV+MIP are shared only by the test-time ARM family (GenARM, MOD, PARM, UniARM, CAGE). The training-time family (MODPO, RiC, CPO, GAPO) more often uses win rate or GPT-judge or reward-vs-reward plots. A paper positioned against PARM should use the HV+MIP family as its primary comparison and add judge-based evidence for the broader audience.

### Gaps
- Dataset and base-model details of RiC, Rewarded Soups, DPA, MetaAligner, MODPO and CPO were not obtained. From memory (unverified): RiC used HH-RLHF and Reddit summarisation with Llama-2-7B, and MODPO used BeaverTails and long-form QA.
- MAVIS and LLMdoctor numbers were not obtained.

## 3. Strongest/latest baselines and direct competitors that touch PARM/GenARM training or scalarization

### Takeaway
The strongest published PARM-protocol baseline is UniARM (Feb 2026, a conditional-ARM architecture change), followed by CAGE (May 2026, training-free) and MAVIS (Aug 2025). I found no paper that applies Tchebycheff or non-convex scalarization to PARM/GenARM-style ARM training. This looks like open positioning space, but my search was limited, so it is not proven.

### Cited Findings
- UniARM numbers (HV / MIP): safety 7B GenARM 97.68 / 1.78, PARM 108.95 / 2.75, UniARM 129.16 / 3.58. Safety 65B GenARM 111.72 / 1.99, PARM 120.85 / 3.52, UniARM 131.81 / 3.76. Helpful with Tulu-2-13B base and Tulu-2-7B ARMs: GenARM 97.37 / 1.07, PARM 119.16 / 1.21, UniARM 125.62 / 1.34. This is +18.5% HV and +30.2% MIP over PARM on 7B safety. It has no GPT judge. — [UniARM HTML](https://arxiv.org/html/2602.09538)
- UniARM changes the architecture (MoSLoRA) and not the training objective or scalarization. This differs from PGC-PARM. Its helpful setup uses a different base (Tulu-2-13B) from PARM's (LLaMA-2-7B-Chat). — [UniARM HTML](https://arxiv.org/html/2602.09538)
- CAGE numbers: safety 7B MOD 114.05 / 0.513, GenARM 110.66 / 0.506, PARM 102.64 / 0.502, CAGE 261.26 / 0.795. Safety 65B GenARM 262.23, PARM 221.96, CAGE 356.32. Helpful (31 vectors, 200 test prompts): GenARM 7.17, CAGE 7.26. In CAGE's own runs PARM sits below MOD and GenARM, and the CAGE paper's text claims do not match its tables (it says ">200%" HV gain, while the tables imply about 129% to 154%). — [CAGE HTML](https://arxiv.org/html/2605.13875)
- Scalarization literature in LLMs: linear scalarization cannot reach the concave parts of a Pareto front (dynamic reward weighting, arXiv 2509.11452). A smooth Tchebysheff method (STOMP) reports the highest hypervolume in 8 of 9 protein-engineering settings (arXiv 2604.13175, April 2026, by the authors' own report). A Stanford CS224R course project tried Chebyshev scalarization with DPO. These are offline/RL-training contexts and not ARM test-time methods. — [arXiv 2509.11452](https://arxiv.org/pdf/2509.11452), [STOMP review](https://www.themoonlight.io/review/pareto-optimal-offline-reinforcement-learning-via-smooth-tchebysheff-scalarization), [emergentmind 2604.13175](https://www.emergentmind.com/papers/2604.13175)
- GAPO/P-GAPO uses gradient-based conflict handling (MGDA-style) in training for helpfulness/harmlessness. It is conceptually the closest "gradient correction" competitor to PGC-PARM's training objective, but it targets policy optimisation (PPO/DPO), not ARMs. — [GAPO](https://arxiv.org/abs/2507.01915)

### Inferences
- PGC-PARM should cite and ideally compare with, or discuss, UniARM (architecture route), CAGE and MAVIS (inference route), and GAPO, MGDA-style methods and the Tchebycheff literature (objective/scalarization route). The user's own repo history mentions STCH and projected-gradient experiments, so the Tchebycheff/GAPO comparison is likely to be the first one reviewers ask for.
- The CAGE vs PARM numbers show baseline results are fragile. Fixing a reference point, normalisation and seeds, and releasing the evaluation code, will help credibility.

### Gaps
- No exhaustive search for "PARM + Tchebycheff/gradient surgery" on arXiv, OpenReview or ICLR/ICML 2026 submissions. Absence is not proven.
- STOMP details come from secondary summaries, not the paper itself.

## 4. Expected minimum experimental scope

### Takeaway
The evidence from the 2025-2026 papers is that a PARM-style paper is expected to cover both PARM tasks, the 7B and 65B settings, and the HV/MIP table against GenARM, PARM and ideally UniARM. A judge-based evaluation is a gap that existing papers leave, so it is a way to differentiate. This section is partly my judgment.

### Cited Findings
- All three follow-ups seen (UniARM, CAGE, PARM itself) use: PKU-SafeRLHF-10K with 2 objectives on Alpaca-7B, Alpaca-65B weak-to-strong, and HH-RLHF with 3 objectives. — [PARM](https://arxiv.org/html/2505.06274v1), [UniARM](https://arxiv.org/html/2602.09538), [CAGE](https://arxiv.org/html/2605.13875)
- None of PARM, UniARM, or CAGE reported GPT-judge or human evaluation (as far as the fetched text showed). Oracles are open-source reward models. — same three links
- Ablation conventions: PBLoRA rank/variant ablation (PARM), efficiency columns (time, trainable parameters). — [PARM](https://arxiv.org/html/2505.06274v1)
- Training-time work (GAPO) additionally tests on HH-RLHF as a second dataset and on Mistral-7B. — [GAPO](https://arxiv.org/abs/2507.01915)

### Inferences (judgment, not cited)
- Minimum: both PARM tasks (2 and 3 objectives), 7B and 65B (w2s), HV and MIP vs GenARM, PARM, MOD, RS, UniARM re-run under one pipeline, the efficiency columns, and an ablation of the new objective component.
- Likely reviewer asks: another base-model family (for example Llama-3 or Qwen), UltraFeedback or HelpSteer for more objectives (4 or 5), an LLM-judge pairwise win rate (checks reward hacking against the Beaver oracle, since the oracle is also the evaluator), human spot-check, multiple seeds with variance, and a Tchebycheff/non-linear scalarization comparison.
- The shared-oracle issue is real: training reward signals and evaluation oracles come from the same Beaver-style family in these papers. A judge-based check is a defensible differentiator.

### Gaps
- No source states reviewer expectations explicitly. This section is inference. I did not read OpenReview reviews of PARM or UniARM.
- HelpSteer/UltraFeedback usage in test-time ARM papers was not confirmed. MetaAligner reportedly uses UltraFeedback.

## Unverified or ambiguous items (flag list)
- "PAL" in the task: matched to 2406.08469 (pluralistic alignment), which is not a Pareto-front method. Treat as unresolved.
- IDs confirmed by fetch: 2505.06274, 2410.08193, 2406.18853, 2310.03708, 2402.19085, 2602.09538, 2605.13875, 2508.13415, 2601.10416, 2507.01915, 2406.08469. Seen only in search listings: 2306.04488, 2402.18571, 2402.10207, 2403.17141, 2604.13175, 2607.01392, 2604.24178, 2509.11452, 2504.16628, 2412.05469, 2509.24610.
- Metric numbers for CAGE and UniARM come from first-party HTML. The unread tail of each page (about 50K characters) may contain more tables, ablations or caveats.
