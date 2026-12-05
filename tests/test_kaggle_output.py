"""scripts/kaggle_common.py `kernel_output`: pages one at a time, a 429 is waited out."""

import pytest

import kaggle_common
from kaggle_common import TooManyRequests


def fake_kaggle(pages, failures=None):
    """`list_page` serving `pages` [(files, next token)] by token; `failures`: token -> how many
    429s to answer before the page. Returns (list_page, fetch, calls, fetched)."""
    by_token = {"": pages[0]}
    for i, (_, nxt) in enumerate(pages[:-1]):
        by_token[nxt] = pages[i + 1]
    left = dict(failures or {})
    calls, fetched = [], []

    def list_page(kernel, token):
        token = token or ""
        calls.append(token)
        if left.get(token, 0) > 0:
            left[token] -= 1
            raise TooManyRequests("429 Client Error: Too Many Requests")
        files, nxt = by_token[token]
        return [(name, f"https://kaggle/{name}") for name in files], "the log", nxt

    def fetch(url, path):
        fetched.append(url.removeprefix("https://kaggle/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")

    return list_page, fetch, calls, fetched


PAGES = [
    (["data/frames/a/000000.png", "data/raw/a.json"], "t1"),
    (["data/frames/a/meta.json", "data/frames/b/000000.png"], "t2"),
    (["manifest.json"], ""),
]


def test_every_page_is_read_and_only_matching_files_are_saved(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(kaggle_common.time, "sleep", waits.append)
    list_page, fetch, calls, fetched = fake_kaggle(PAGES)
    saved = kaggle_common.kernel_output(
        "u/k", tmp_path, r"^(manifest\.json|data/frames/[^/]+/meta\.json)$",
        list_page=list_page, fetch=fetch, pause_s=2,
    )  # fmt: skip
    assert calls == ["", "t1", "t2"]
    assert fetched == ["data/frames/a/meta.json", "manifest.json"]
    assert saved == [tmp_path / "data/frames/a/meta.json", tmp_path / "manifest.json"]
    assert waits == [2, 2]  # a pause between pages, none after the last
    assert (tmp_path / "k.log").read_text(encoding="utf-8") == "the log"


def test_a_429_asks_the_same_page_again_after_a_growing_wait(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(kaggle_common.time, "sleep", waits.append)
    list_page, fetch, calls, fetched = fake_kaggle(PAGES, failures={"t1": 2})
    kaggle_common.kernel_output(
        "u/k", tmp_path, r"^manifest\.json$",
        list_page=list_page, fetch=fetch, pause_s=1, wait_s=10,
    )  # fmt: skip
    assert calls == ["", "t1", "t1", "t1", "t2"]  # never back to the first page
    assert waits == [1, 10, 20, 1]
    assert fetched == ["manifest.json"]


def test_it_gives_up_after_the_last_try(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_common.time, "sleep", lambda s: None)
    list_page, fetch, calls, _ = fake_kaggle(PAGES, failures={"": 9})
    with pytest.raises(TooManyRequests):
        kaggle_common.kernel_output("u/k", tmp_path, "x", list_page=list_page, fetch=fetch, tries=3)
    assert calls == ["", "", ""]
