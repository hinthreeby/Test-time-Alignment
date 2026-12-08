# Phase 18 outputs

This directory is produced only by the Phase-18 confirmation pipeline. `data_split_audit.json` is the authority for whether GPU phases may run. `CONFIRMATION_DATA_READY` permits confirmatory execution; `EXPLORATORY_DATA_READY` permits only explicitly labeled Phase-17 data reuse. All other statuses block training, and no mode opens FINAL_HOLDOUT.
