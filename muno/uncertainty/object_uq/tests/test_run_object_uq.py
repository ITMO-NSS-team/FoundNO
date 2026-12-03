"""Проводка run_object_uq без данных: фиктивные пайплайн / data_processor."""
from __future__ import annotations

import types

import numpy as np
import pytest
import torch

ouq = pytest.importorskip("run_object_uq")
run = ouq.run


class _Loader(list):
    @property
    def dataset(self):
        return range(sum(b[0]["x"].shape[0] for b in self))


def test_evaluate_task_and_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "DTYPE", torch.float64)
    g = torch.Generator().manual_seed(0)
    batches = _Loader(
        {0: {"x": torch.randn(2, 3, 4, 16, 16, dtype=torch.float64, generator=g),
             "y": torch.randn(2, 2, 4, 16, 16, dtype=torch.float64, generator=g)}}
        for _ in range(2)
    )
    lifting = torch.nn.Identity()
    core = lambda x: x[:, :2]  # noqa: E731
    pipeline = {"lifting": lifting, "projection": torch.nn.Identity(),
                "test_loader": batches, "val_eval_loader": batches}
    norm = types.SimpleNamespace(mean=torch.zeros(1, 2, 1, 1, 1, dtype=torch.float64),
                                 std=torch.ones(1, 2, 1, 1, 1, dtype=torch.float64), eps=0.0)
    dp = types.SimpleNamespace(preprocess=lambda s, training=False, batched=True: s,
                               device=torch.device("cpu"),
                               out_normalizer=types.SimpleNamespace(normalizers=[norm]))
    monkeypatch.setattr(run, "build_task_pipeline", lambda *a, **k: pipeline)
    monkeypatch.setattr(run, "build_data_processor", lambda *a, **k: (dp, "cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    args = ouq.parse_args(["--config", "c", "--core-checkpoint", "a", "--lift-checkpoint-dir", "a",
                           "--proj-checkpoint-dir", "a", "--in-normalizers", "a",
                           "--out-normalizers", "a", "--fields", "error,target",
                           "--max-samples", "3", "--no-progress"])
    cfg = {"adapter": {"variable_names": ["u", "v"]}}
    res = ouq.evaluate_task(args, cfg, 0, {}, core, {}, "toy")
    assert res["samples"] == 3 and res["channels"] == ["u", "v"]
    assert res["nrmse"].shape == (2, 4)
    for f in ("error", "target"):
        assert res["autocorr"][f]["rho_mean"].shape == (2, 4, 9)
        assert np.isfinite(res["autocorr"][f]["L_mean"]).all()
    res.update(task_name="toy", status="ok")
    rows = ouq.save_task_outputs(res, tmp_path)
    assert len(rows) == 2 * 2 * 4
    assert (tmp_path / "plots" / "target_v_C_r_grid.png").exists()


def test_parse_args_rejects_unknown_field():
    with pytest.raises(SystemExit):
        ouq.parse_args(["--config", "c", "--core-checkpoint", "a", "--lift-checkpoint-dir", "a",
                        "--proj-checkpoint-dir", "a", "--in-normalizers", "a",
                        "--out-normalizers", "a", "--fields", "error,std"])
