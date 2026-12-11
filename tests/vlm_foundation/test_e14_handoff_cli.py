"""Exercise the file-based E14 handoff with a mock model and synthetic H3."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from PIL import Image

from scripts import run_vlm_e14 as runner
from scripts.evaluate_vlm_assistant import json_bytes
from src.vlm import contracts as c, evidence as e

from . import evidence_fixtures as ef, fixtures as f
from .test_formal_e14_pair import SyntheticBackend, formal_case, kb_release  # reused fixtures


@pytest.fixture
def locked_handoff(formal_case, tmp_path):
    a, b, options, _ = formal_case
    root = tmp_path / "h3"
    root.mkdir()
    image_root = root / "images"
    image_root.mkdir()
    scoped_images = []
    local_paths = {}
    for i, row in enumerate(a.trusted.manifest.images.values(), start=1):
        path = image_root / f"rgb-{i}.png"
        Image.new("RGB", (128, 128), color=(i * 32, 80, 128)).save(path)
        scoped_images.append(replace(row, image_digest=f.digest(path.read_bytes())))
        local_paths[row.image_ref] = path.name
    (root / "image_map.json").write_bytes(json_bytes(local_paths))

    raw = {
        "manifest": ef.ndjson(*scoped_images),
        "questions": a.artifacts["fixture/questions.ndjson"],
        "annotations": a.artifacts["fixture/annotations.ndjson"],
        "audit": b"Synthetic H3 scope audit fixture.\n",
        "rubric": b"Synthetic rubric decision fixture.\n",
        "question_policy": options["question_policy"],
        "review_plan": json_bytes({
            "rubric_version": ef.RUBRIC_VERSION, "reviewer_ids": list(ef.review_rubric().reviewer_ids),
            "adjudicator_id": ef.review_rubric().adjudicator_id, "shuffle_seed": 42,
            "fields": ["vqa_correct", "vietnamese_level"], "agreement_weights": {},
            "review_image_refs": {row.image_id: f"approved-review/{i}" for i, row in enumerate(scoped_images)},
        }),
    }
    for variant, item in (("a", a), ("b", b)):
        config = yaml.safe_load(item.config)
        config["shared"]["manifest_sha256"] = f.digest(raw["manifest"])
        raw[f"config_{variant}"] = yaml.safe_dump(config).encode("utf-8")
    files = {}
    for name, data in raw.items():
        path = root / name
        path.write_bytes(data)
        files[name] = {"path": path.name, "sha256": f.digest(data)}

    git_sha = subprocess.run(["git", "-C", str(runner.ROOT), "rev-parse", "HEAD"], check=True, capture_output=True,
                             text=True, timeout=10).stdout.strip()
    lock = root / "handoff.json"
    lock.write_bytes(json_bytes({
        "lock_ref": a.trusted.approved_lock_ref, "protocol_revision": ef.START, "git_sha": git_sha,
        "environment_ref": "synthetic-cpu-review-fixture", "scope_ref": "fixture-vlm-eval-audited",
        "files": files,
    }))
    common = ["--handoff", str(lock), "--lock-sha256", f.digest(lock.read_bytes())]
    inputs = ["--image-root", str(image_root), "--image-map", str(root / "image_map.json")]
    return common, inputs


def _read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _write(path, rows):
    path.write_bytes(b"".join((json.dumps(row) + "\n").encode("utf-8") for row in rows))


def _unexpected_side_effect(*args, **kwargs):
    pytest.fail("formal E14 reached an input or backend before the policy gate")


@pytest.mark.parametrize(("action", "options"), [
    ("check", ["--image-root", "images"]),
    ("run", ["--image-root", "images", "--run-dir", "run", "--model-dir", "model"]),
    ("packets", ["--run-dir", "run", "--review-dir", "review"]),
    ("score", ["--run-dir", "run", "--review-dir", "review", "--labels-1", "first",
               "--labels-2", "second", "--report", "report"]),
])
def test_e14_default_commands_block_before_handoff(action, options, monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_e14_handoff", _unexpected_side_effect)
    args = [action, "--handoff", "handoff.json", "--lock-sha256", "0" * 64, *options]
    assert runner.main(args) == 2
    assert "E14 POLICY_BLOCKED: native formal E14 is locked" in capsys.readouterr().err


def test_e14_native_cli_exits_before_creating_output(tmp_path):
    run_dir = tmp_path / "run"
    proc = subprocess.run(
        [
            sys.executable, "-I", "-S", "-B", "-X", "utf8",
            str(runner.ROOT / "scripts/run_vlm_e14.py"), "run",
            "--handoff", str(tmp_path / "missing.json"), "--lock-sha256", "0" * 64,
            "--image-root", str(tmp_path), "--run-dir", str(run_dir), "--model-dir", str(tmp_path),
        ],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=15, check=False,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "E14 POLICY_BLOCKED: native formal E14 is locked" in proc.stderr
    assert not run_dir.exists()


def test_e14_native_python_entry_points_are_locked(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_e14_handoff", _unexpected_side_effect)
    assert runner.main(["check", "--handoff", "handoff.json", "--lock-sha256", "0" * 64],
                       backend_factory=runner.native_backend) == 2
    assert c.ErrorCode.POLICY_BLOCKED.value in capsys.readouterr().err
    with pytest.raises(c.ContractError) as run_error:
        runner._run(None, None, runner.native_backend)
    assert run_error.value.code is c.ErrorCode.POLICY_BLOCKED
    with pytest.raises(c.ContractError) as backend_error:
        with runner.native_backend(tmp_path, None, tmp_path / "run"):
            pytest.fail("native backend was entered")
    assert backend_error.value.code is c.ErrorCode.POLICY_BLOCKED
    assert not (tmp_path / "run").exists()


def test_e14_handoff_cli_runs_pair_and_finishes_review(locked_handoff, tmp_path):
    common, inputs = locked_handoff
    backend = SyntheticBackend()

    @contextmanager
    def mock_backend(_path, _profile, _dir):
        yield backend, None, None

    assert runner.main(["check", *common, *inputs], backend_factory=mock_backend) == 0
    run_dir, review_dir = tmp_path / "run", tmp_path / "review"
    run_args = ["--run-dir", str(run_dir)]
    assert runner.main(["run", *common, *inputs, *run_args, "--model-dir", str(tmp_path)],
                       backend_factory=mock_backend) == 0
    assert len(backend.generated) == 8
    pair = json.loads((run_dir / "run_pair.json").read_bytes())
    assert len(pair["preflight"]) == 5 and sum(row["verified_both"] for row in pair["preflight"]) == 4
    for ref in pair["eval_refs"]:
        benchmark = json.loads((run_dir / ref["experiment_id"] / ref["run_id"] / "benchmark_summary.json").read_bytes())
        assert benchmark["measured_invocations"] == 4 and benchmark["failed_invocations"] == 2
        assert benchmark["validated_answer_ms"]["n"] == 2 and benchmark["pre_dispatch_slots"] == 1

    review_args = ["--review-dir", str(review_dir)]
    assert runner.main(["packets", *common, *run_args, *review_args], backend_factory=mock_backend) == 0
    assert runner.main(["packets", *common, *run_args, *review_args], backend_factory=mock_backend) == 0
    pack = _read(review_dir / "responses.ndjson")
    assert len(pack) == 4 and all("eval_ref" not in row and "raw_model_output" not in row for row in pack)
    assert b"scorer-only answer" not in (review_dir / "responses.ndjson").read_bytes()

    score_args = ["score", *common, *run_args, *review_args]
    for i in (1, 2):
        rows = _read(review_dir / f"reviewer_{i}_blank.ndjson")
        for j, row in enumerate(rows):
            row["labels"] = {"vqa_correct": i == 1 or j > 0, "vietnamese_level": "clear"}
            row["submitted_at"] = ef.FINISH
        label_path = tmp_path / f"labels_{i}.ndjson"
        _write(label_path, rows)
        score_args.extend([f"--labels-{i}", str(label_path)])
    pending = tmp_path / "pending.json"
    assert runner.main([*score_args, "--report", str(pending)], backend_factory=mock_backend) == 3
    first = json.loads(pending.read_bytes())
    assert len(first["pending_response_ids"]) == 1
    decisions = _read(tmp_path / "pending_adjudication_blank.ndjson")
    assert decisions[0]["response_id"] in first["pending_response_ids"]
    decisions[0]["final_labels"] = {"vqa_correct": False, "vietnamese_level": "clear"}
    decisions[0]["resolution_note"] = "Synthetic adjudication."
    resolved = tmp_path / "decisions.ndjson"
    _write(resolved, decisions)

    final = tmp_path / "final.json"
    assert runner.main([*score_args, "--adjudications", str(resolved), "--report", str(final)],
                       backend_factory=mock_backend) == 0
    report = json.loads(final.read_bytes())
    assert report["status"] == "SCORED" and report["paired_vqa"]["question_pairs"] == 5
    assert report["agreement_before_adjudication"]["vqa_correct"]["percent_agreement"]["percent"] == 75
    assert sum(branch["cohort"]["vqa_accuracy"]["numerator"] for branch in report["branches"].values()) == 3


def test_e14_cli_refuses_changed_handoff_before_dispatch(locked_handoff, tmp_path, capsys):
    common, inputs = locked_handoff
    lock = Path(common[1])
    lock.write_bytes(lock.read_bytes() + b"\n")
    run_dir = tmp_path / "rejected_run"
    assert runner.main(["run", *common, *inputs, "--run-dir", str(run_dir), "--model-dir", str(tmp_path)],
                       backend_factory=_unexpected_side_effect) == 2
    assert not run_dir.exists()
    assert c.ErrorCode.HASH_MISMATCH.value in capsys.readouterr().err
