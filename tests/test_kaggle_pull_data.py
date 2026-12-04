"""scripts/kaggle_pull_data.py: which files are fetched and how kernel outputs are merged."""

import re

import pytest

import kaggle_pull_data


@pytest.mark.parametrize(
    ("path", "wanted"),
    [
        ("data/raw/a.json", True),
        ("data/raw/a.npy", False),
        ("data/frames/a/meta.json", True),
        ("data/frames/a/000001.png", False),
        ("data/detections/a.csv", True),
        ("data/tracks/settings/a.json", True),
        ("data/results/a.json", True),
        ("manifest.json", False),
        ("weights/frame_cnn.pt", False),
    ],
)
def test_only_what_evaluation_reads_is_fetched(path, wanted):
    assert bool(re.match(kaggle_pull_data.WANTED, path)) is wanted


def _output(root, **folders):
    for folder, names in folders.items():
        for name in names:
            path = root / "data" / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(folder)
    return root


def test_the_first_kernel_with_a_folder_gives_it(tmp_path):
    stage2 = _output(tmp_path / "k2", raw=["a.json"], frames=["a/meta.json"])
    stage5 = _output(tmp_path / "k5", results=["a.json"], raw=["old.json"])
    out = tmp_path / "out"
    out.mkdir()
    taken = kaggle_pull_data.merge([("me/k2", stage2), ("me/k5", stage5)], out)
    assert taken == {"raw": "me/k2", "frames": "me/k2", "results": "me/k5"}
    assert sorted(p.name for p in (out / "raw").iterdir()) == ["a.json"]
    assert (out / "frames" / "a" / "meta.json").exists()


def test_a_non_empty_out_folder_is_refused(tmp_path):
    (tmp_path / "x").write_text("")
    with pytest.raises(SystemExit, match="not empty"):
        kaggle_pull_data.main(["me/k", "--out", str(tmp_path)])
