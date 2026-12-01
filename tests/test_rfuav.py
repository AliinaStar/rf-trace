"""Stage 1: subset jobs, the pure core and the idempotent conversion (fake downloads)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rftrace.config import ThresholdSettings
from rftrace.contracts import read_raw_iq, read_raw_meta
from rftrace.io.__main__ import main
from rftrace.io.rfuav import build_raw_record, convert, list_jobs, parse_xml

THRESHOLD = ThresholdSettings(
    nfft=512,
    pool_rows=8,
    noise_percentile=20,
    margin_db=8.0,
    min_area_cells=6,
    closing=3,
    edge_mhz=3.0,
)
FS = 20e6
FC = 2.4e9
XML = {"SampleRate": str(FS), "CenterFrequency": str(FC), "ReferenceSNRLevel": "9"}
REVISION = "abc123"

SUBSET = {
    "source": "kitofrank/RFUAV",
    "revision": REVISION,
    "slice_s": 1.0,
    "models": [
        {
            "model": "DJI AVATA2",
            "archive": "DJI AVATA2.rar",
            "split_mode": "by_session",
            "sessions": [
                {
                    "session_id": "rfuav-dji-avata2-s00003",
                    "pack": "DJI AVATA2/VTSBW=10/pack1",
                    "xml": "DJI AVATA2/VTSBW=10/pack1.xml",
                    "slices": [{"start": 0, "split": "train"}, {"start": 5, "split": "train"}],
                }
            ],
        },
        {
            "model": "YUNZHUO H16",
            "archive": "YUNZHUO H16.rar",
            "split_mode": "in_session",
            "sessions": [
                {
                    "session_id": "rfuav-yunzhuo-h16-s00047",
                    "pack": "YUNZHUO H16/pack1",
                    "xml": "YUNZHUO H16/pack1.xml",
                    "slices": [{"start": 0, "split": "val", "t": [0.02, 0.04]}],
                },
                {
                    "session_id": "rfuav-yunzhuo-h16-s00047",
                    "pack": "YUNZHUO H16/pack2",
                    "xml": "YUNZHUO H16/pack2.xml",
                    "slices": [{"start": 0, "split": "test", "t": [0.02, 0.04]}],
                },
            ],
        },
    ],
}


def _iq(n: int = 1_000_000, seed: int = 0) -> np.ndarray:
    """Noise with one strong tone burst, 2 ms to 4 ms, 3 MHz above the centre."""
    rng = np.random.default_rng(seed)
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (0.05 / np.sqrt(2))
    i0, i1 = int(0.002 * FS), int(0.004 * FS)
    iq[i0:i1] += 0.5 * np.exp(2j * np.pi * 3e6 * np.arange(i1 - i0) / FS)
    return iq.astype(np.complex64)


def _fake_fetch(calls: list):
    """Writes small synthetic slices and the xml of each pack instead of downloading."""

    def fetch(source, revision, archive, members, dest):
        calls.append((source, revision, archive, list(members)))
        for member in members:
            path = dest / member
            path.parent.mkdir(parents=True, exist_ok=True)
            if member.endswith(".xml"):
                tags = "".join(f"<{k}>{v}</{k}>" for k, v in XML.items())
                path.write_text(f"<Settings>{tags}</Settings>", encoding="utf-8")
            else:
                _iq().tofile(path)

    return fetch


def test_jobs_name_every_slice_and_keep_packs_of_one_session_apart():
    jobs = list_jobs(SUBSET)
    ids = [j.record_id for j in jobs]
    assert len(ids) == len(set(ids)) == 4
    assert ids[0] == "rfuav-dji-avata2-s00003-pack1-00"
    assert jobs[1].iq_member == "DJI AVATA2/VTSBW=10/pack1_5-6s.iq"
    assert (jobs[2].split, jobs[3].split) == ("val", "test")  # per slice, not per session
    assert jobs[2].t_range == (0.02, 0.04) and jobs[0].t_range is None
    assert jobs[2].session_id == jobs[3].session_id


def test_a_record_id_named_twice_is_an_error():
    subset = {**SUBSET, "models": [SUBSET["models"][0], SUBSET["models"][0]]}
    with pytest.raises(ValueError, match="twice"):
        list_jobs(subset)


def test_core_fills_the_meta_and_draws_boxes():
    iq, meta = build_raw_record(
        _iq(),
        XML,
        record_id="r1",
        session_id="s1",
        split="test",
        model="DJI AVATA2",
        threshold=THRESHOLD,
    )
    assert len(iq) == 1_000_000
    assert (meta.source, meta.receiver, meta.split, meta.session_id) == (
        "rfuav",
        "usrp",
        "test",
        "s1",
    )
    assert (meta.sample_rate, meta.center_freq, meta.snr_db) == (FS, FC, 9.0)
    assert meta.duration == pytest.approx(0.05)
    assert meta.labels.model == "DJI AVATA2" and meta.labels.device is None
    assert meta.labels.boxes
    burst = meta.labels.boxes[0]
    assert burst.t_start < 0.004 and burst.t_end > 0.002
    assert burst.f_low < FC + 3e6 < burst.f_high


def test_core_cuts_t_range_and_boxes_follow_the_cut():
    iq, meta = build_raw_record(
        _iq(),
        XML,
        record_id="r1",
        session_id="s1",
        split="val",
        model="m",
        threshold=THRESHOLD,
        t_range=(0.01, 0.04),
    )
    assert len(iq) == int(0.03 * FS)
    assert meta.duration == pytest.approx(0.03)
    assert meta.labels.boxes == []  # the burst at 2-4 ms was cut away


@pytest.mark.parametrize(
    ("xml", "iq", "message"),
    [
        ({"CenterFrequency": "2.4e9"}, np.zeros(1000, np.complex64), "SampleRate"),
        (XML, np.zeros(1000, np.complex128), "complex64"),
        ({**XML, "SampleRate": "fast"}, np.zeros(1000, np.complex64), "not a number"),
    ],
)
def test_core_rejects_bad_input(xml, iq, message):
    with pytest.raises(ValueError, match=message):
        build_raw_record(
            iq, xml, record_id="r", session_id="s", split="train", model="m", threshold=THRESHOLD
        )


def test_snr_is_null_when_the_xml_has_none():
    xml = {k: v for k, v in XML.items() if k != "ReferenceSNRLevel"}
    _, meta = build_raw_record(
        _iq(), xml, record_id="r", session_id="s", split="train", model="m", threshold=THRESHOLD
    )
    assert meta.snr_db is None


def test_parse_xml_reads_flat_settings():
    data = b"<?xml version='1.0' encoding='utf-8'?><S><SampleRate>1e8</SampleRate><X/></S>"
    assert parse_xml(data) == {"SampleRate": "1e8", "X": ""}


def test_convert_writes_every_record_then_a_second_run_writes_nothing(tmp_path):
    calls: list = []
    counts = convert(SUBSET, THRESHOLD, tmp_path, smoke=False, fetch=_fake_fetch(calls))
    assert counts == {"records": 4, "written": 4, "skipped": 0}
    assert [c[2] for c in calls] == [
        "DJI AVATA2.rar",
        "YUNZHUO H16.rar",
    ]  # one download per archive
    assert calls[0][:2] == ("kitofrank/RFUAV", REVISION)

    ids = [j.record_id for j in list_jobs(SUBSET)]
    for record_id in ids:
        meta = read_raw_meta(tmp_path / "raw" / f"{record_id}.json")
        assert meta.record_id == record_id
        iq = read_raw_iq(tmp_path / "raw" / f"{record_id}.npy")
        assert len(iq) == round(meta.duration * meta.sample_rate)
    assert read_raw_meta(tmp_path / "raw" / f"{ids[3]}.json").split == "test"
    assert not any((tmp_path / "rfuav_src").rglob("*.iq"))  # sources are deleted

    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "raw").iterdir()}
    again = convert(SUBSET, THRESHOLD, tmp_path, smoke=False, fetch=_fake_fetch(calls))
    assert again == {"records": 4, "written": 0, "skipped": 4}
    assert len(calls) == 2  # nothing was downloaded again
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / "raw").iterdir()}


def test_an_unfinished_record_is_redone(tmp_path):
    convert(SUBSET, THRESHOLD, tmp_path, smoke=False, fetch=_fake_fetch([]))
    first = list_jobs(SUBSET)[0].record_id
    (tmp_path / "raw" / f"{first}.json").unlink()  # as after a crash between .npy and .json
    counts = convert(SUBSET, THRESHOLD, tmp_path, smoke=False, fetch=_fake_fetch([]))
    assert counts["written"] == 1
    assert (tmp_path / "raw" / f"{first}.json").exists()


def test_a_record_with_meta_but_no_iq_is_redone(tmp_path):
    """A raw/ folder filled from `rftrace-raw` (the .json only, D11) still gets its IQ."""
    convert(SUBSET, THRESHOLD, tmp_path, smoke=False, fetch=_fake_fetch([]))
    for npy in (tmp_path / "raw").glob("*.npy"):
        npy.unlink()
    calls: list = []
    counts = convert(SUBSET, THRESHOLD, tmp_path, smoke=False, fetch=_fake_fetch(calls))
    assert counts == {"records": 4, "written": 4, "skipped": 0}
    assert len(list((tmp_path / "raw").glob("*.npy"))) == 4
    assert len(calls) == 2  # one download per archive again


def test_smoke_converts_only_a_handful(tmp_path):
    counts = convert(SUBSET, THRESHOLD, tmp_path, smoke=True, fetch=_fake_fetch([]))
    assert 0 < counts["records"] < 4
    assert counts["written"] == counts["records"]


def test_smoke_converts_only_the_records_listed_in_the_subset(tmp_path):
    listed = ["rfuav-yunzhuo-h16-s00047-pack1-00", "rfuav-yunzhuo-h16-s00047-pack2-00"]
    calls: list = []
    subset = {**SUBSET, "smoke_records": listed}
    counts = convert(subset, THRESHOLD, tmp_path, smoke=True, fetch=_fake_fetch(calls))
    assert counts == {"records": 2, "written": 2, "skipped": 0}
    assert {c[2] for c in calls} == {"YUNZHUO H16.rar"}  # the AVATA2 archive is not downloaded
    assert sorted(p.stem for p in (tmp_path / "raw").glob("*.json")) == sorted(listed)


def test_a_smoke_record_outside_the_subset_is_an_error(tmp_path):
    subset = {**SUBSET, "smoke_records": ["nope"]}
    with pytest.raises(ValueError, match="not in the subset"):
        convert(subset, THRESHOLD, tmp_path, smoke=True, fetch=_fake_fetch([]))


def test_smoke_records_are_ignored_without_smoke(tmp_path):
    subset = {**SUBSET, "smoke_records": ["rfuav-yunzhuo-h16-s00047-pack1-00"]}
    counts = convert(subset, THRESHOLD, tmp_path, smoke=False, fetch=_fake_fetch([]))
    assert counts["records"] == 4


def _write_run(tmp_path: Path, revision: str = REVISION) -> Path:
    subset = tmp_path / "subset.yaml"
    subset.write_text(yaml.safe_dump(SUBSET), encoding="utf-8")
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "run_id": "2026-11-17-mh-1-test",
                "stage": 1,
                "inputs": [f"kitofrank/RFUAV@{revision}"],
                "smoke": False,
                "seed": 0,
                "read": {
                    "subset": subset.as_posix(),
                    "threshold": THRESHOLD.model_dump(),
                },
            }
        ),
        encoding="utf-8",
    )
    return config


def test_cli_runs_a_config_end_to_end(tmp_path, capsys):
    config = _write_run(tmp_path)
    code = main(["--config", str(config), "--data-dir", str(tmp_path / "d")], fetch=_fake_fetch([]))
    assert code == 0
    assert "4 records, 4 written" in capsys.readouterr().out
    assert len(list((tmp_path / "d" / "raw").glob("*.json"))) == 4


def test_cli_refuses_inputs_that_do_not_match_the_subset_revision(tmp_path):
    config = _write_run(tmp_path, revision="other")
    with pytest.raises(SystemExit, match="inputs must list"):
        main(["--config", str(config), "--data-dir", str(tmp_path / "d")], fetch=_fake_fetch([]))
