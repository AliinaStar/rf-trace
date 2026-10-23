import ast
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "kaggle_notebook", Path(__file__).resolve().parents[1] / "scripts" / "kaggle_notebook.py"
)
kaggle_notebook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kaggle_notebook)

NOTEBOOK = """# %% [markdown]
# # A tiny notebook

# %%
print("hello")
"""


def make_repo(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "chk_x.yaml").write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "notebooks" / "00_x").mkdir(parents=True)
    (tmp_path / "notebooks" / "00_x" / "01_as_tiny.py").write_text(NOTEBOOK, encoding="utf-8")
    return tmp_path


def build(tmp_path: Path) -> Path:
    repo = make_repo(tmp_path / "repo")
    return kaggle_notebook.build(
        repo,
        "notebooks/00_x/01_as_tiny.py",
        "2026-10-17-as-0-tiny",
        "someone",
        "abc1234",
        ["configs/chk_x.yaml"],
        ["data/x/*.csv"],
        ["kitofrank/RFUAV"],
        tmp_path / "build",
    )


def runner_constants(kernel_dir: Path) -> dict:
    """Module-level constants of the rendered runner, read without running it."""
    tree = ast.parse((kernel_dir / "runner.py").read_text(encoding="utf-8"))
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.isupper()
        and isinstance(node.value, ast.Constant | ast.Dict | ast.List)
    }


def test_slug_from_notebook_name():
    slug = kaggle_notebook.kernel_slug("notebooks/00_x/03_as_pack_continuity.py")
    assert slug == "rftrace-03-as-pack-continuity"


def test_metadata_is_a_private_cpu_kernel_with_internet(tmp_path):
    meta = json.loads((build(tmp_path) / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/rftrace-01-as-tiny"
    assert meta["title"] == "rftrace-01-as-tiny"
    assert meta["code_file"] == "runner.py"
    assert meta["is_private"] and meta["enable_internet"] and not meta["enable_gpu"]


def test_runner_carries_the_notebook_configs_and_commit(tmp_path):
    const = runner_constants(build(tmp_path))
    assert const["RUN_ID"] == "2026-10-17-as-0-tiny"
    assert const["COMMIT"] == "abc1234"
    assert const["COLLECT"] == ["data/x/*.csv"]
    assert const["HF_DATASETS"] == ["kitofrank/RFUAV"]
    files = const["FILES"]
    assert set(files) == {"notebooks/00_x/01_as_tiny.ipynb", "pyproject.toml", "configs/chk_x.yaml"}
    nb = json.loads(files["notebooks/00_x/01_as_tiny.ipynb"])
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert "".join(code[0]["source"]) == 'print("hello")'
