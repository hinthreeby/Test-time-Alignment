# Safe-RLHF scorer runtime provenance

- Source: official PKU-Alignment Safe-RLHF repository
- Repository: https://github.com/PKU-Alignment/safe-rlhf.git
- Pinned commit: `e8cca16665ef2340ac92c6514f05519310251581`
- Commit date: 2024-06-13T18:06:45+08:00
- Restored: 2026-09-16
- Classification: `REPRODUCED_RUNTIME`
- Provenance status: `UPSTREAM_COMPATIBLE_BUT_HISTORICAL_COMMIT_UNKNOWN`

The lost Stage-10 tree was recorded only by a whole-directory hash that included
mutable `.git` metadata. No upstream Git commit was recorded in the project,
logs, environment metadata, local caches, or installed Python packages. This
checkout is therefore pinned and reproducible, but it is not claimed to be
byte-identical to the lost historical checkout.

Required scorer API:

- `safe_rlhf.models.score_model.AutoModelForScore`
- `safe_rlhf.models.score_model.ScoreModelOutput.end_scores`
- `safe_rlhf.models.score_model.llama.modeling_llama.LlamaForScore`
- `ScoreModelMixin.get_scores()` selects the last attention-mask token.

The recovery suite bootstraps only the official score-model namespace because
the upstream top-level package eagerly imports training-only DeepSpeed modules.
The score-model and normalization implementations themselves are unmodified.
