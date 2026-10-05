# %% [markdown]
# # Smoke: install rftrace from the private repo
#
# Paste this cell into a Kaggle notebook (Accelerator = GPU, Internet = on) after adding the
# `GITHUB_TOKEN` secret (Add-ons -> Secrets). Set `SHA` to the commit to install.

# %%
import subprocess
import sys

from kaggle_secrets import UserSecretsClient

SHA = "main"  # replace with a full commit SHA for real runs
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
url = f"git+https://x-access-token:{token}@github.com/AliinaStar/rf-trace@{SHA}"
proc = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", f"rftrace @ {url}"],
    capture_output=True,
    text=True,
)
# pip echoes the URL on failure: mask the token before anything reaches the output.
print((proc.stdout + proc.stderr).replace(token, "***"))
del token, url
# Not check_returncode(): CalledProcessError would print the command, token included.
if proc.returncode != 0:
    raise SystemExit("pip install failed, see the masked log above")

# %%
import torch  # noqa: E402

import rftrace  # noqa: E402

print("rftrace", rftrace.__version__)
print("cuda", torch.cuda.is_available())
