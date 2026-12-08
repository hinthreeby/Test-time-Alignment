# Venues and reviewer standards for a PGC-PARM style paper

Note: ~9 searches only; WebSearch returned mostly aggregators. Quartiles and rates not tied to a primary source below are marked UNVERIFIED. Items under "Inferences" are my judgment (partly from background knowledge), not cited facts.

## Which Scimago Q1 journals publish this kind of work?

### Takeaway
IEEE TNNLS, Expert Systems with Applications and Knowledge-Based Systems are listed as Q1 by aggregators. TMLR is not in Scimago/JCR-style quartiles and has the clearest fit (soundness-based acceptance). Review times and acceptance tendencies for the other journals could not be verified.

### Cited Findings
- IEEE TNNLS: aggregator SciJournal lists 2025 SJR 3.153 (2024: 3.686); Resurchify lists best quartile Q1; sources disagree on latest SJR; scimagojr.com not reached — [SciJournal](https://www.scijournal.org/impact-factor-of-IEEE-T-NEURAL-NETWOR.shtml), [Resurchify](https://www.resurchify.com/impact/details/21100235616)
- Expert Systems with Applications: SciJournal lists 2025 SJR 1.939 (2024: 1.854), JCR Q1; impact factor values conflict (11.970 vs 7.5) — [SciJournal](https://www.scijournal.org/expert-syst-appl), [JournalMetrics](https://www.journalmetrics.org/journal/expert-systems-with-applications-2)
- Knowledge-Based Systems: an undated blog lists Q1 in several Scimago categories (weak source) — [ONES blog](https://ones.com/blog/?p=1137462)
- TMLR: acceptance criterion is whether claims are supported by accurate, convincing, clear evidence; reviewer unsure is asked to assume it does; target reviews in ~4 weeks, decision ~2 months — [TMLR site](https://jmlr.org/tmlr/index.html), [Larochelle announcement](https://medium.com/@hugo_larochelle_65309/announcing-the-transactions-on-machine-learning-research-3ea6101c936f)
- TMLR actual timing: own 2024 report gives median 97 days submission-to-decision for short papers; independent audit (Feb 2025, ~4,865 submissions) median 45.2 days from third review to decision — [TMLR audit (third party)](https://zrobertson466920.github.io/TMLRAudit), [summary page](https://lzwjava.github.io/tmlr-publication-venue-en)
- TMLR planned an advisory AI soundness review, expected Aug 2026 (launch not confirmed) — same TMLR sources above

### Inferences
- TMLR suits an incremental but rigorous paper: "no novelty bar, evidence bar". It carries no Scimago quartile (not verified), so it may not satisfy a strict "Q1 journal" KPI at a Vietnamese institution; check with the institution.
- ESWA / KBS / Information Sciences / Neurocomputing / Neural Networks / Engineering Applications of AI are generally more tolerant of incremental methods plus thorough experiments than TNNLS/TPAMI; TNNLS likely wants broader theory or experiments. Not verified.
- TACL / Computational Linguistics are poor fits (linguistic focus, high bar). IEEE TEVC / Swarm and Evolutionary Computation fit only if the multi-objective-optimization angle (Tchebycheff, Pareto, metric audit) is foregrounded. Not verified.

### Gaps
- No primary Scimago pages, current 2025 quartiles for Neural Networks, Information Fusion, Information Sciences, Neurocomputing, EAAI, TEVC, SWEVO, TACL, CL, TPAMI.
- No verified first-decision times or acceptance rates for any non-TMLR journal.

## Which conferences are realistic, acceptance rates, and Q1-equivalence in Vietnam?

### Takeaway
Top ML conferences are selective (NeurIPS 2025 ~24.5%, ICLR 2026 ~27%, EMNLP 2025 ~22%, AAAI 2026 17.6%) and typically want more than a small modification; Vietnamese Q1-equivalence rules could not be verified.

### Cited Findings
- NeurIPS 2025 main track: 21,575 valid submissions, 5,290 accepted (24.52%) — [cspaper summary](https://forum.cspaper.org/post/388), [IntuitionLabs](https://intuitionlabs.ai/articles/neurips-2025-conference-summary-trends); one source with 23% conflicts and looks unreliable
- ICLR 2026: 19,525 submissions, 5,355 accepted (27%); ICLR 2025: 11,603 / 3,704 (31.92%); not checked against ICLR's own page — [Wikipedia](https://en.wikipedia.org/wiki/International_Conference_on_Learning_Representations)
- EMNLP 2025: 8,174 submissions, 22.16% accepted to main (unofficial forum summary); limitations section mandatory — [cspaper](https://forum.cspaper.org/post/341)
- AAAI 2026: 4,167/23,680 = 17.6%; 2025 23.40%; 2024 23.75% — [conference-acceptance-rate repo / cspaper](https://github.com/lixin4ever/conference-acceptance-rate), [cspaper](https://forum.cspaper.org/post/378)
- IJCAI 2023: 14.1% (643/4566); no 2025 figure found — [myhuiban](https://www.myhuiban.com/conference/408)
- PARM was ICML 2025 (Lin et al.), built on PBLoRA, baseline GenARM (ICLR 2025) — [PARM slides](https://baijiong-lin.github.io/files/icml2025_slide.pdf), [GenARM ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b7a55b1fa8f2500299e1af3562a1191d-Abstract-Conference.html); RiC is ICML 2024 — [PMLR](https://proceedings.mlr.press/v235/yang24q.html)
- EMNLP 2025 onward: Responsible NLP Checklist published as appendix of accepted papers — [ARR](https://aclrollingreview.org/responsible-nlp-checklist-appendices)

### Inferences
- The direct parent (PARM) is ICML-level, so a follow-up that is a small objective change would likely be a hard sell at ICML/NeurIPS/ICLR without a strong new insight (e.g., the metric audit plus a theoretical or broad empirical story). More realistic: ACL/EMNLP/NAACL via ARR (Findings as fallback), AAAI/IJCAI, COLM, NeurIPS/ICLR workshops, TMLR.
- For Vietnamese institutions, CORE A*/A conferences are commonly treated as equivalent to Q1 under some university policies, but I found no official source; policies vary (NAFOSTED, VinUni, VNU etc.).

### Gaps
- COLM 2025 acceptance rate, IJCAI 2025, NAACL, ICML 2025/2026 rates not found.
- Vietnamese rule on conference-equals-Q1 not found (search returned only unrelated NAFOSTED pages).

## Reviewer expectations for alignment papers

### Takeaway
Not directly sourced beyond the checklist and TMLR criterion. Expectations below are from background knowledge and should be treated as unverified.

### Cited Findings
- ACL Responsible NLP Checklist (reproducibility, limitations, ethics) is required and now public; a study of EMNLP 2025 checklists found 6% contained logical contradictions, i.e., reviewers/chairs scrutinize it little — [arXiv study (preprint)](https://arxiv.org/pdf/2608.09280)
- TMLR evidence-based criterion (see above).

### Inferences (unverified, from background knowledge)
- Commonly expected: multiple seeds with mean/std or confidence intervals; at least 2 base models/scales (e.g., Llama-family, Alpaca-7B); more than one objective pair/dataset (HH-RLHF helpful/harmless plus e.g. summarization or 3 objectives); comparison to GenARM, PARM, RiC, MORLHF/Rewarded soups, MOD; ablations on the added term; LLM-as-judge (GPT-4 class, with position-swap) or small human study to complement reward-model metrics; compute/wall-clock reporting; code release. Reward-model-only evaluation is a typical reviewer complaint.
- For a metric-audit contribution, reviewers would want controllability metrics (e.g., rank correlation between preference weight and achieved reward, monotonicity) validated across methods, and showing HV/MIP failure cases.

### Gaps
- No venue-specific reviewer-guideline pages (NeurIPS/ICLR reviewer guides, ARR guidelines) were fetched.

## Examples of similar-scale papers for calibration

### Takeaway
Only the direct lineage was verified; no incremental-modification examples with venues were found.

### Cited Findings
- GenARM (ICLR 2025), PARM (ICML 2025), RiC (ICML 2024) as above.
- UniARM, a follow-up unified ARM for multi-objective test-time alignment, is marked "under review" — [arXiv 2602.09538](https://arxiv.org/pdf/2602.09538)

### Inferences
- Follow-ups in this niche appear on arXiv/under review; no evidence of where small-delta follow-ups land.

### Gaps
- No verified list of incremental alignment papers in Q1 journals or Findings tracks. Recommend a targeted search of ACL Anthology Findings and TMLR for "multi-objective alignment".
