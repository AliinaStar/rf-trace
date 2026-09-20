# %% [markdown]
# # <question this notebook answers>
#
# - **Owner:** <initials>
# - **Stage:** <0–6 or scenes>
# - **Status:** active | frozen
# - **Inputs:** `data/<stage folder>` @ <Kaggle dataset version> / `tests/fixtures`
# - **Answer:** <one sentence, filled in when frozen>

# %%
from pathlib import Path

import numpy as np

# Kaggle mounts inputs under /kaggle/input; locally we use the repo's data/ folder.
DATA = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("data")
RUNS = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("runs")

# %%
# Work goes here. Read from DATA, write to RUNS only.
print(DATA, RUNS, np.__version__)

# %% [markdown]
# ## Conclusion
#
# <what was seen, what it means for the next step, link to docs/experiments/<run_id>.yaml if any>
