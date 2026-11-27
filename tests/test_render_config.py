"""scripts/genkai/render_config.py: fills the @KEY@ fields of a config template and refuses a mismatch between the template and the values.
Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_render_config.py`."""
import importlib.util
import os

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
spec = importlib.util.spec_from_file_location("render_config", os.path.join(ROOT, "scripts", "genkai", "render_config.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def test_fields_are_replaced_everywhere():
    assert rc.render("a: @X@\nb: @X@/@Y@\n", {"X": "1", "Y": "2"}) == "a: 1\nb: 1/2\n"


def test_backslash_n_in_a_value_becomes_a_line_break():
    assert rc.render("list:\n@L@\nend\n", {"L": "  - a\\n  - b"}) == "list:\n  - a\n  - b\nend\n"


def test_a_field_without_a_value_is_an_error():
    with pytest.raises(SystemExit, match="Y"):
        rc.render("@X@ @Y@", {"X": "1"})


def test_a_value_the_template_does_not_use_is_an_error():
    with pytest.raises(SystemExit, match="Z"):
        rc.render("@X@", {"X": "1", "Z": "3"})


def test_text_without_fields_passes_through_and_dots_are_not_fields():
    assert rc.render("# the @...@ fields\nplain\n", {}) == "# the @...@ fields\nplain\n"


def test_main_reads_and_writes_files(tmp_path):
    src, dst = tmp_path / "t.yaml", tmp_path / "o.yaml"
    src.write_text("run: @RUN@\n")
    rc.main(["render_config.py", str(src), str(dst), "RUN=dp_full"])
    assert dst.read_text() == "run: dp_full\n"


def test_the_checked_in_dp_template_renders_with_the_fields_the_job_script_gives():
    out = rc.render(open(os.path.join(ROOT, "configs", "yue_en_zjg_flowdp.yaml")).read(), {"ENCODER": "/zr/ckpt/best_en/enc.ckpt", "PHONE_OVERRIDE": "null", "OUT": "/out", "EPOCHS": "3", "WORKERS": "2", "BATCH": "16", "LR": "3e-4", "SPK_OVERRIDE": "null", "EXCLUDE": "null", "DATASETS": "    - /a\\n    - /b"})
    assert "@" not in out.replace("@...@", "") and "    - /a\n    - /b\n" in out and "max_epochs: 3" in out and "dirpath: /out" in out and "init_ckpt: /zr/ckpt/best_en/" in out
    assert "  exclude_ids: null" in out and "  phone_override: null" in out


def test_the_dp_template_passes_drop_lists_to_the_datamodule():
    import yaml

    out = rc.render(open(os.path.join(ROOT, "configs", "yue_en_zjg_flowdp.yaml")).read(), {"ENCODER": "/zr/ckpt/best_en/enc.ckpt", "PHONE_OVERRIDE": "null", "OUT": "/out", "EPOCHS": "3", "WORKERS": "2", "BATCH": "16", "LR": "3e-4", "SPK_OVERRIDE": "null", "EXCLUDE": "[/d/drop_mce.txt, /d/drop_zjg.txt]", "DATASETS": "    - /a"})
    line = next(x for x in out.splitlines() if x.strip().startswith("exclude_ids:"))
    assert yaml.safe_load(line.strip())["exclude_ids"] == ["/d/drop_mce.txt", "/d/drop_zjg.txt"]


# ----------------------------------------------------------------------------------------------------------------------------- scripts/genkai/zjg_shards.py

spec2 = importlib.util.spec_from_file_location("zjg_shards", os.path.join(ROOT, "scripts", "genkai", "zjg_shards.py"))
zs = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(zs)


def test_shards_without_a_filter_are_all_kept_in_numeric_order():
    names = ["shard_010", "shard_002", "shard_100", "shard_001.tmp", "notes.txt"]
    assert zs.select(names) == ["shard_002", "shard_010", "shard_100"]


def test_shards_are_interleaved_by_residue():
    names = [f"shard_{i:03d}" for i in range(10)]
    assert zs.select(names, 4, {0, 1}) == ["shard_000", "shard_001", "shard_004", "shard_005", "shard_008", "shard_009"]
    assert zs.select(names, 4, {3}) == ["shard_003", "shard_007"]


def test_the_parts_of_a_four_way_split_cover_every_shard_once():
    names = [f"shard_{i:03d}" for i in range(326)]
    parts = [zs.select(names, 4, {k}) for k in range(4)]
    assert sorted(sum(parts, [])) == names and sum(len(p) for p in parts) == 326


def test_an_unfinished_shard_is_never_kept_even_when_filtered():
    assert zs.select(["shard_004.tmp", "shard_004"], 4, {0}) == ["shard_004"]


def test_the_encoder_run_template_renders_with_the_fields_its_job_script_gives():
    import yaml

    out = rc.render(open(os.path.join(ROOT, "configs", "yue_en_encoder_run.yaml")).read(), {"OUT": "/o", "WORKERS": "4", "INIT": "/i.ckpt", "PHONE_OVERRIDE": "/p.json",
                    "SPK_OVERRIDE": "/s.npz", "EXCLUDE": "[/d.txt]", "DATASETS": "    - /a\\n    - /b"})  # fmt: skip
    assert "@" not in out.replace("@...@", "") and "    - /a\n    - /b\n" in out and "init_ckpt: /i.ckpt" in out and "dirpath: /o" in out
    line = next(x for x in out.splitlines() if x.strip().startswith("exclude_ids:"))
    assert yaml.safe_load(line.strip())["exclude_ids"] == ["/d.txt"]
