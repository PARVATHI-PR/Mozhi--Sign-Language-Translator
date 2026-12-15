# Superseded feature cache

This first train/dev-only copy predates exact-video duplicate removal and is retained as an audit trail for the initial pilot runs. It includes the duplicate train/dev sample identified by `audit_report.md`; do not use it for model selection. Use `data_v3/`, whose `removed_duplicates.json` records the four exact sampled-video arrays excluded from train/dev. Neither directory contains the test split.
