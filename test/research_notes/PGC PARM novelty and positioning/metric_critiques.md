# Critiques and limitations of HV and MIP for preference-controllable multi-objective LLM alignment, and alternatives

Research limits: about 12 tool calls. Search summaries were produced by a tool, and some PDFs were unreadable. Items marked UNVERIFIED were not confirmed against a primary source.

## Q1. Where were HV and MIP introduced or used in LLM alignment, and how are they defined?

### Takeaway
HV is the classic Zitzler-Thiele indicator. In LLM test-time alignment, HV and MIP appear as a pair in PARM (ICML 2025) and in follow-ups such as UniARM. The papers define MIP loosely as the mean of <alpha, q>, with no stated normalization and no stated reference point value in the text I could read. I could not trace who first coined "MIP".

### Cited Findings
- PARM defines HV_z(S) = Lebesgue measure of {p | exists q in S: q <= p <= z}, where z is "the reference point". The reference value is not given in the text I read. No normalization is mentioned. HV is cited to Zitzler & Thiele (1998). — [PARM arXiv HTML](https://arxiv.org/html/2505.06274)
- PARM defines MIP as the average inner product between preference vectors alpha and the corresponding evaluation rewards q. No normalization is mentioned and no specific origin is cited for MIP. Sec. 5.1 cites "Zhang et al. (2024c)" for "two widely-used multi-objective metrics". I could not identify that reference. — [PARM](https://arxiv.org/html/2505.06274)
- PARM evaluation setup: safety alignment uses 11 preference vectors (step 0.1) and two Beaver-7b reward/cost models from Ji et al. 2023. The helpful-assistant task uses 36 vectors and three open-source RMs (GPT-2-large helpful and harmless, plus a humor classifier). Evaluation is by a single set of RMs, one per objective. — [PARM](https://arxiv.org/html/2505.06274)
- UniARM uses HV with a reference point z ("convergence and diversity") and MIP as the mean dot product between each preference vector and its reward vector. Its normalization and reference point are in Appendix D, which I could not read. — [UniARM](https://arxiv.org/html/2602.09538)
- Other papers report HV and MIP with the same definitions, including "Common-agency Games for Multi-Objective Test-Time Alignment". I did not confirm its authors or venue. — [arXiv 2605.13875](https://arxiv.org/pdf/2605.13875)
- Search-snippet numbers (UNVERIFIED against the paper's tables): PARM-7B HV 113.38 and MIP 2.59 versus GenARM HV 99.34 and MIP 0.80 on PKU-SafeRLHF-10K; the paper's abstract-level claim is a 14.1% HV gain. — [PARM](https://arxiv.org/pdf/2505.06274)
- The reference point choice affects HV interpretation. APEX uses base-model performance as the reference point. — [APEX arXiv 2601.06574](https://arxiv.org/pdf/2601.06574)
- Hypervolume has also been used as a training objective (hypervolume maximization for multi-objective LLM alignment, Mukherjee et al.). — [arXiv 2412.05469](https://arxiv.org/html/2412.05469v1)
- GenARM (ICLR 2025) does multi-objective weighting of several ARMs, but I could not confirm that it reports HV or MIP. — [GenARM](https://arxiv.org/pdf/2410.08193v4)

### Inferences
- If PARM-style code uses an unnormalized MIP, the reward scales of the two evaluator RMs directly weight MIP. A higher-reward-on-both-axes model scores higher MIP without any preference-following. This matches your own concern.
- Reference point and normalization should be stated explicitly in your audit, because the literature leaves them underspecified.

### Gaps
- Original definitions and reference-point values in the PARM and UniARM Appendix D were not read. The MOD, Rewards-in-Context, Rewarded Soups and MODPO papers were not checked for HV or MIP usage. I could not identify "Zhang et al. 2024c".

## Q2. Published critiques of HV and MIP, and metrics that check preference correspondence

### Takeaway
There is a direct published critique of HV in the MORL setting: it "fails to capture the extent to which each individual solution complies with its inducing preference". Per-objective Spearman rank correlation between weight and return is proposed as the alternative. I found no LLM-alignment paper that critiques MIP, or that shows HV invariance under alpha-output swapping.

### Cited Findings
- de las Heras Molins et al. (2026), "Controllability in preference-conditioned multi-objective reinforcement learning". They say HV is a proxy for diversity but "fails to capture the extent to which each individual solution complies with its inducing preference". They add that HV is sensitive to the reference point and biased toward central regions. They say expected utility overstates achievable utility, cosine similarity shows marginal differences and misses the sign of misalignment, and sparsity "cannot measure whether solutions comply with the given preference". — [arXiv 2605.10585](https://arxiv.org/html/2605.10585)
- The same paper's proposed metric is per-objective controllability: the expected value of Spearman's rho between each objective's weight and the return, summed over objectives. Kendall's tau is mentioned as an alternative when only monotonicity is assumed. The range is -1 to 1. — [arXiv 2605.10585](https://arxiv.org/html/2605.10585)
- Pareto Conditioned Networks note that HV can be difficult to interpret and also report an epsilon-indicator; HV depends on a fixed reference point. — [PCN arXiv 2204.05036](https://arxiv.org/pdf/2204.05036)
- Pareto-front shape-agnostic Pareto set learning argues that preference-based PSL methods do not always give a better approximation of the Pareto set, and that preference sampling must adapt to front shape. It proposes optimizing a similarity measure such as HV instead of relying on preference vectors. — [arXiv 2408.05778](https://arxiv.org/html/2408.05778v1)
- Zhang et al. (NeurIPS 2023) frame Pareto set learning as HV maximization. — [paper](https://papers.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf)
- PSL-MORL pairs HV with sparsity. — [arXiv 2501.06773](https://arxiv.org/html/2501.06773v2)
- LLM steering: a 2026 moral-reasoning control paper reports a per-prompt mean Spearman correlation plus a Monotonicity Violation Rate (counting adjacent decreases after sorting by control strength). I did not read the paper directly. — [arXiv 2605.03609](https://arxiv.org/pdf/2605.03609)
- MATO (2026) measures "steerability" by sweeping a weight from 1 to 0 and plotting the empirical Pareto front, and reports that training-free methods collapsing preferences into one prompt show limited steerability. I could not read the full text. — [arXiv 2605.25342](https://arxiv.org/pdf/2605.25342)
- "Barriers to Pareto Steerability in Preference-Conditioned LLM Alignment" (ICLR 2026 workshop). It identifies an optimization gap and a geometric gap. The page names no metrics and does not mention HV. — [ICLR page](https://iclr.cc/virtual/2026/10014649)
- Controllable Preference Optimization (CPO) uses explicit preference scores as conditions for controllable multi-objective alignment. — [arXiv 2402.19085](https://arxiv.org/html/2402.19085v3)
- Cosine similarity between preference and objective vector appears as a (weak) metric in the MORL paper above.

### Inferences
- HV is a set function of the reward points only, so it is invariant to which alpha produced which output. This follows from the HV definition, and the MORL paper's critique makes the same point in words. Your swap test makes it empirical and specific to LLM alignment.
- The rank-correlation family (Spearman, Kendall, monotonicity violation rate) is the closest published alternative to your tests. Cite it as support.
- MIP not being normalized for overall reward level is your own finding; I found no published critique of it.

### Gaps
- No published critique of MIP was found. Terms like "preference alignment error" and "steerability" gave no canonical metric. EMO/TEVC literature was not searched in depth. The "Zhang 2024c" origin of MIP is unresolved.

## Q3. Single-evaluator problems (reward hacking, Goodhart, evaluator disagreement) and multi-evaluator protocols

### Takeaway
Evaluating with the same family of RMs that guides generation invites over-optimization and Goodhart effects. Ensembles reduce but do not remove the problem. I found no paper that studies multi-objective Pareto alignment evaluation with evaluator disagreement, so a second independent evaluator is a reasonable, possibly novel, addition.

### Cited Findings
- Gao, Schulman and Hilton (ICML 2023) show that proxy-RM reward keeps rising while a gold RM's reward falls with optimization strength. — [arXiv 2210.10760](https://arxiv.org/abs/2210.10760)
- "Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking" (arXiv 2312.09244). Ensemble members share error patterns, and RMs that look similar in distribution can differ under shift. — [summary page](https://tldr.takara.ai/p/2312.09244)
- Survey, "Reward Hacking in the Era of Large Models" (2604.13602). It notes that human objectives are multi-criteria and that more capable evaluators do not automatically resist over-optimization. — [arXiv 2604.13602](https://arxiv.org/pdf/2604.13602)
- HedgeTune limits how far a proxy reward is pushed at inference time. — [arXiv 2506.19248](https://arxiv.org/html/2506.19248v1)
- PARM's own evaluation uses a single set of RMs (Beaver-7b reward and cost models for safety alignment). — [PARM](https://arxiv.org/html/2505.06274)

### Inferences
- If the guiding ARMs are trained on the same preference data as the evaluator RMs (PKU-SafeRLHF), evaluation is not independent. A second evaluator from a different training source, or an LLM judge, addresses this.

### Gaps
- No LLM-judge protocols specific to multi-objective test-time alignment were found. The survey and Helping or Herding claims come from summaries, not full-text reads.

## Q4. Is the shuffle-alpha / Control-MIP idea already published?

### Takeaway
I found no source that uses a shuffled-preference null with MIP or HV, or anything named Control-MIP. Related ideas exist under other names, so claim only the specific combination and cite the nearest precedents.

### Cited Findings
- A search for shuffled-weight, permutation and null baselines for controllability returned only the MORL controllability paper. It uses a non-conditioned MOPPO variant as the "non-controllable baseline", not a permutation null; I did not confirm whether it has a shuffled-weight control. — [arXiv 2605.10585](https://arxiv.org/pdf/2605.10585)
- Rank-correlation metrics (Spearman, Kendall) are a built-in null at 0 for no association, which serves a similar role. — [arXiv 2605.10585](https://arxiv.org/html/2605.10585)
- The Monotonicity Violation Rate in LLM steering is another related metric. — [arXiv 2605.03609](https://arxiv.org/pdf/2605.03609)

### Inferences
- Permutation tests are a generic statistical technique, so avoid claiming the shuffle idea itself as novel. What may be new is applying it as MIP_orig - E[MIP_shuffled] and combining it with a reverse-preference test and a one-output-for-all-alpha test to audit HV and MIP in LLM alignment. This is an inference from absence of evidence.
- The one-output-for-all-alpha test is analogous to the non-conditioned baseline in the MORL controllability paper.

### Gaps
- Absence of evidence only. I did not search statistics or EMO venues (IEEE TEVC, EMO) specifically for permutation-based preference-alignment indicators, and did not read the appendices of PARM, UniARM or MATO. Re-check before publication, as 2026 preprints appear frequently.
