# rf-signal-detection

Detecting RF emitters in spectrograms: IQ recordings -> STFT tiles -> YOLO.

Laptops have no GPU here. **All training runs on Kaggle**; the laptop only edits code and runs
tests on tiny fixtures. See [CLAUDE.md](CLAUDE.md) for the full loop.

## Quick start (laptop)

```bash
uv sync --extra cpu --extra dev
uv run pytest
uv run python -m rfyolo.train --config configs/debug.yaml --epochs 1 --fraction 0.02
```

## Running on Kaggle

```bash
git push                                    # the kernel clones this exact SHA
uv run python scripts/kaggle_run.py --config configs/yolo_s.yaml --wait
uv run python scripts/kaggle_pull.py        # best.pt + results.csv + manifest.json -> runs/
```
