# Experiment journal

One file per run, append-only. Files never conflict on merge and `run_id` needs no coordination.

- `run_id` = file name = `YYYY-MM-DD-<initials>-<stage>-<slug>`, e.g. `2026-09-25-as-det-yolov8n-base`
- machine fields (`commit`, `config`, `inputs`, `metrics`) are copied from the run's `manifest.json`
- human fields (`baseline`, `conclusion`) are filled by whoever ran it, possibly later
- failed runs are recorded too — "tried X, failed because Y" is Discussion material

Never edit or delete old entries. `docs/experiments.md` is generated:

```bash
uv run python scripts/journal.py
```
