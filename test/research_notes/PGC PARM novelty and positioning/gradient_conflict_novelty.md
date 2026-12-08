# PGC-PARM novelty: anchor-preserving projected STCH correction vs. gradient-conflict / Pareto-stationarity literature

Note on method: ~12 searches/fetches. Primary pages fetched only for 2605.12771 (abstract) and the GAPO ACL page (abstract); everything else is from search snippets. Items marked [UNVERIFIED] were not confirmed by any fetched/search result in this session (IDs from memory); do not cite them without checking.

## Q1. What do PCGrad, CAGrad, GEM/A-GEM, MGDA, Nash-MTL, FAMO, Aligned-MTL, IMTL, GradDrop, STCH and "Tchebycheff + projection" papers do, and how does each differ from PGC?

### Takeaway
No prior method found uses a Tchebycheff (STCH) gradient as the correction direction, projects it against the linear-scalarization gradient g0, and keeps g0 as an explicit anchor (g0.g >= ||g0||^2). The nearest mechanisms are A-GEM (one-sided projection against a reference gradient), CAGrad (g0 anchor, but correction chosen by max-min over per-task gradients), and Aligned-MTL (convergence to predefined weights). PGC is best described as a new combination of known primitives.

### Cited Findings
- STCH (Lin, Zhang, Yang, Liu, Wang, Zhang; ICML 2024) smooths Tchebycheff scalarization so it is differentiable, still recovers all Pareto solutions under mild conditions, converges much faster than classic TCH, and is extended to Pareto set learning; code github.com/Xi-L/STCH. It is a loss-level scalarization with no gradient projection. — [arXiv 2402.19078](https://arxiv.org/abs/2402.19078v3)
- PCGrad: for pairs of per-task gradients with g_i.g_j < 0, project one onto the normal plane of the other. Operates on per-objective gradients, pairwise, no scalarization anchor, no descent guarantee on a specific scalarized loss. — [survey 2501.10945 / alphaxiv summary](https://alphaxiv.org/abs/2501.10945v2); [search summary of PCGrad](https://arxiv.org/html/2402.19078v1) (PCGrad original arXiv 2001.06782 [UNVERIFIED in session])
- CAGrad (Liu et al., NeurIPS 2021): solves max_d min_i <g_i,d> s.t. ||d - g0|| <= c||g0||, where g0 is the average gradient; includes GD and MGDA as special cases; claims convergence to stationary points of the average loss. Closest in having an average-gradient anchor, but the correction is a max-min over per-task gradients (needs all per-task grads + a small QP), the trust region is a ball not a projection, and the guarantee is on convergence not g0.g >= ||g0||^2 by construction. The "any 0<=c<1" convergence condition came only from a third-party summary; verify in the paper. — [arXiv 2110.14048](https://arxiv.org/pdf/2110.14048)
- A-GEM (Chaudhry et al., ICLR 2019): replaces GEM's per-task constraints with a single constraint on average memory gradient g_ref; if g.g_ref < 0, project g onto the half-space. Structurally the nearest "projection against a reference gradient" rule, but here the projected vector is the current-task gradient and the reference is a different loss; PGC projects the correction d and leaves g0 intact. — [arXiv 1812.00420](https://arxiv.org/pdf/1812.00420); GEM original arXiv 1706.08840 [UNVERIFIED in session]
- MGDA family: finds a common descent direction (min-norm in convex hull of gradients) via QP; used for Pareto stationarity. Ignores preference/scalarization anchor. — [search summary](https://arxiv.org/html/2402.19078v1); original arXiv 1810.04650 [UNVERIFIED]
- Aligned-MTL (CVPR 2023): aligns orthogonal components of the gradient system; provable convergence to optimum for predefined task weights. Weighted-objective-faithful like PGC, but is a gradient-matrix conditioning (SVD) approach, not Tchebycheff. — [arXiv 2305.19000](https://ar5iv.labs.arxiv.org/html/2305.19000)
- FAMO: O(1) loss-weight adaptation to decrease all task losses at roughly equal rates; no gradient projection. — [arXiv 2306.03792](https://arxiv.org/pdf/2306.03792.pdf)
- Nash-MTL: bargaining-game gradient combination; ~12x slower than a competing method on CelebA in one paper; can stop once Pareto front is reached (suboptimal for fixed weights). arXiv ID 2202.01017 [UNVERIFIED]. — [Aligned-MTL/related comparisons snippet](https://arxiv.org/pdf/2502.08585)
- IMTL and GradDrop: not researched in session; no verified details. [UNVERIFIED] (GradDrop recalled as arXiv 2010.06808.)
- "Tchebycheff + gradient conflict" closest hit: Adaptive Smooth Tchebycheff Attention for Multi-Objective Policy Optimization (Murillo-Gonzalez, Ali, Liu; RSS 2026). A conflict-driven controller sets STCH smoothness (mu) from real-time gradient interference; a snippet says it applies a modified PCGrad at the objective level and defines a Conflict Ratio. Abstract alone does not say whether projection is applied to STCH gradients. RL/robotics, not preference-conditioned reward models, no anchor guarantee reported. — [arXiv 2605.12771](https://arxiv.org/abs/2605.12771); [PDF snippet](https://arxiv.org/pdf/2605.12771)
- Another hit (arXiv 2410.21764, OMD-TCH, online mirror descent for Tchebycheff) addresses TCH nonsmoothness, no projection. — [arXiv 2410.21764](https://arxiv.org/abs/2410.21764v1)

### Inferences
- PGC difference table: anchor = g0 (linear scalarization at preference alpha) vs CAGrad average gradient (same idea, different correction); correction direction = d = g_STCH - g0 (single vector from the same forward pass, no per-objective gradient matrix or QP) vs CAGrad/MGDA/Nash/Aligned (need all per-task gradients); projection one-sided and applied to correction (conflict only with the anchor) vs PCGrad pairwise task-task and A-GEM projecting the primary gradient; guarantee g0.g >= ||g0||^2 follows trivially from removing the negative component of d along g0 (it is weaker than a convergence theorem).
- Algebraically, when d.g0 < 0, g = g0 + lambda*(d - (d.g0/||g0||^2) g0) = (1 - lambda*c) g0 + lambda*d_perp component structure; this is an A-GEM/PCGrad-type projection with a Tchebycheff-derived vector, so a reviewer can describe it as "PCGrad/A-GEM with STCH as the second gradient."
- Note STCH gradient is itself a reweighted linear combination sum_i w_i(L) alpha_i grad L_i (softmax weights), so d = sum_i (w_i-1)... alpha_i grad L_i: PGC is effectively an adaptive-per-sample loss reweighting with a projection safeguard. This is my derivation, not cited.

### Gaps
- Did not read PCGrad, MGDA, GEM, Nash-MTL, IMTL, GradDrop primary papers; IDs flagged unverified.
- Did not read full text of 2605.12771 to determine whether it projects STCH gradients (closest potential prior art; must be read).
- No exhaustive search for "STCH + PCGrad/CAGrad" in 2025-2026 beyond 2-3 queries; a hit could exist.

## Q2. Preference-conditioned / Pareto set learning (PHN, COSMOS, EPO, PaMaL, etc.) with projected or Tchebycheff gradient corrections?

### Takeaway
Yes for pieces: PHN-EPO uses an EPO direction per preference, STCH itself extends to Pareto set learning, PMGDA uses preference-based descent directions via LP/QP. None found uses a projected correction that preserves a linear-scalarization anchor. Pareto-set-learning is the strongest field overlap for a reviewer.

### Cited Findings
- Pareto HyperNetworks (Navon et al.): preference ray -> target network weights; PHN-EPO uses EPO update direction for each hypernetwork output. EPO alternates aligning to preference and pushing to the front, needs an LP per iteration, positive objectives only. — [arXiv 2010.04104](https://arxiv.org/pdf/2010.04104); [PMGDA](https://arxiv.org/pdf/2402.09492)
- COSMOS: preference as extra input + cosine-similarity penalty to align solution with preference; mu hard to tune; approximate. — [PMGDA paper 2402.09492](https://arxiv.org/pdf/2402.09492); [survey 2501.10945](https://arxiv.org/pdf/2501.10945)
- PMGDA (Zhang et al.): preference-based multiple gradient descent with LP/QP subproblems. — [arXiv 2402.09492](https://arxiv.org/pdf/2402.09492)
- STCH Pareto set learning variant: trains preference-conditioned model with STCH loss, reports best on 10 of 11 benchmarks. — [arXiv 2402.19078](https://arxiv.org/html/2402.19078v3). This means "preference-conditioned model + STCH loss" is known; PGC's novelty must rest on the anchor-projection and its application to PARM.
- Survey covering PCGrad, STCH, preference-conditioned networks, Pareto set learning together: [arXiv 2501.10945](https://arxiv.org/pdf/2501.10945)
- 2025 Stein-variational hypernetwork Pareto set learning: [arXiv 2506.06715](https://arxiv.org/html/2506.06715v1) (not shown to use projection).
- PaMaL: not found/verified in session.

### Inferences
- PHN-EPO is the best "preference-conditioned model with corrected gradient direction" precedent; difference: EPO needs per-objective gradients+LP and targets preference-ray alignment, PGC is cheap and keeps g0 as the anchor.

### Gaps
- PaMaL not verified; I did not open the surveys' sections to see if a "scalarization-anchored projection" appears under another name.

## Q3. P-GAPO and 2024-2026 LLM multi-objective alignment with gradient conflict handling

### Takeaway
P-GAPO is the nearest LLM-alignment paper by name (preference-aware, MGDA-based, rescaled gradients) but is policy fine-tuning, not a preference-conditioned reward model, and has no Tchebycheff/projection-on-anchor. RACO (clipped CAGrad for DPO) is the closest in "keep user weights" spirit.

### Cited Findings
- GAPO / P-GAPO (Li, Zhang, Xu, Xue, Ao, He; ACL 2025, pp. 11214-11232): MGDA-based fine-tuning with adaptive per-objective gradient rescaling; P-GAPO incorporates user preferences to reach Pareto solutions fitting them. — [ACL 2025.acl-long.549](https://aclanthology.org/2025.acl-long.549/); arXiv 2507.01915 per [alphaxiv](https://alphaxiv.org/abs/2507.01915v1)
- RACO, Reward-free Alignment for Conflicting Objectives: clipped CAGrad variant for DPO-style pairwise data; argues linear aggregation is ill-suited under conflicting gradients; clipping ensures no objective is upweighted beyond its assigned importance (preserves user trade-off). Philosophically close (preserve preference weights while resolving conflict). — [arXiv 2602.02495](https://arxiv.org/abs/2602.02495)
- PAMA: argues MGDA/PCGrad/CAGrad are computationally infeasible for LLMs and gives a closed-form convex multi-objective RLHF solution. Supports the "cheap" selling point of PGC. — [arXiv 2508.07768](https://arxiv.org/html/2508.07768v1)
- OrthAlign: orthogonal-subspace gradient projection to avoid interference between preference objectives. — [arXiv 2509.24610](https://www.arxiv.org/pdf/2509.24610)
- Pareto-Lenient Consensus (Apr 2026): critiques static linear scalarization and rigid gradient projection in alignment. Content not read. — [arXiv 2604.05965](https://arxiv.org/html/2604.05965)
- Multi-Action-Head DPO: shared backbone, per-objective heads. — [alphaxiv 2510.01167](https://alphaxiv.org/overview/2510.01167v1)
- PARM (the base method): single ARM conditioned via PBLoRA, ICML 2025, code github.com/Baijiong-Lin/PARM. Note PARM's author Baijiong Lin is in the same research circle as STCH (Xi Lin / Zhang group) [affiliation overlap not verified]. — [arXiv 2505.06274](https://arxiv.org/abs/2505.06274)
- MODPO, Rewards-in-Context, CPO, AMoPO, MORLHF: not searched/verified in session; none recalled as using gradient projection [UNVERIFIED].

### Inferences
- Reviewer will place PGC alongside GAPO/RACO/PAMA as "gradient-conflict handling for MO alignment," but PGC differs in being (a) for a preference-conditioned test-time reward model, (b) Tchebycheff-based, (c) per-sample-batch single-pass with no per-objective gradients.
- PAMA's infeasibility claim and cost argument is useful for positioning, but PGC does not need per-objective gradients only if the STCH grad is obtained via autograd on the single combined loss (it is, per the method description).

### Gaps
- No search on MODPO/RiC/CPO/AMoPO/MORLHF; unknown whether any pairs a Tchebycheff objective with PARM-type training.
- Full text of GAPO, RACO, Pareto-Lenient Consensus not read.

## Q4. Verdict and strongest reviewer objection

### Takeaway
Moderate-low novelty at the algorithm level (a new, cheap composition of STCH + one-sided anchor projection), defensible mainly as an empirical/engineering contribution for PARM. Strongest objection: "It is just PCGrad/A-GEM-style projection where the second gradient is STCH, i.e. an adaptively reweighted linear scalarization with a descent safeguard; CAGrad already gives an average-gradient-anchored correction with a stronger guarantee."

### Cited Findings
- (all grounded in Q1-Q3 citations above; no new sources)

### Inferences
- Likely reviewer objections, ranked:
  1. "Just A-GEM / PCGrad with STCH as the reference/correction" ([A-GEM](https://arxiv.org/pdf/1812.00420), PCGrad).
  2. "Just CAGrad with c=lambda-like trust region around g0" ([CAGrad](https://arxiv.org/pdf/2110.14048)); counter: CAGrad's correction is max-min over per-task gradients, PGC uses a Tchebycheff vector and a projection; but expect a request for a CAGrad baseline.
  3. "Guarantee g0.g >= ||g0||^2 is trivial and gives nothing for the Pareto/Tchebycheff objective; no convergence-to-Pareto-stationary claim." Also, because g keeps full g0 plus an orthogonal-to-g0 piece, it is only an anchor guarantee, not guaranteed STCH descent.
  4. "STCH already trains preference-conditioned models (STCH paper's Pareto set learning); mixing lambda*STCH + linear is a convex-combination loss" ([STCH](https://arxiv.org/abs/2402.19078v3)). Ablation needed: loss mix (1-lambda)L_lin + lambda L_STCH vs projected version.
  5. Concurrent/related: Adaptive STCH (2605.12771), RACO (2602.02495), P-GAPO (ACL 2025) must be cited and ideally compared.
- Recommended mandatory baselines/ablations: linear (g0), STCH-only, loss-mix, unprojected g0+lambda*d, PCGrad-on-objectives, CAGrad (c matched), A-GEM-style projection of g_STCH onto g0 half-space; plus lambda sweep and cosine(g0,d) statistics showing how often d.g0<0.
- Framing suggestion: claim "anchor-preserving, zero-parameter, single-pass correction for preference-conditioned reward models," not a new gradient-conflict theory.

### Gaps
- Cannot rule out an unpublished/concurrent paper with the same construction; search coverage was limited (~12 calls). Recommend one more pass on Google Scholar for "Tchebycheff" + "projection"/"conflict-averse" + "preference-conditioned" and a full read of 2605.12771.
