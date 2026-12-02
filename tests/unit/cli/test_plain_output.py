# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for plain (non-TTY) CLI summary output without ANSI escapes."""

from __future__ import annotations

import logging
import sys
from unittest.mock import MagicMock

import pandas as pd
import pytest

from aiconfigurator.cli.report_and_save import (
    _check_power_data_available,
    _plot_worker_setup_table,
    log_final_summary,
)
from aiconfigurator.logging_utils import setup_logging, use_plain_cli_output
from aiconfigurator.sdk.pareto_analysis import draw_pareto_to_string

pytestmark = pytest.mark.unit

_ESC = "\x1b["


@pytest.fixture(autouse=True)
def mock_stdout_isatty(monkeypatch):
    mock = MagicMock(return_value=True)
    monkeypatch.setattr(sys.stdout, "isatty", mock)
    return mock


@pytest.fixture(autouse=True)
def _reset_logging_after_test(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    setup_logging(no_color=False)
    yield
    monkeypatch.delenv("NO_COLOR", raising=False)
    setup_logging(no_color=False)


def test_cli_parser_accepts_no_color(cli_parser):
    base = [
        "default",
        "--model-path",
        "Qwen/Qwen3-32B",
        "--total-gpus",
        "8",
        "--system",
        "h200_sxm",
    ]
    assert cli_parser.parse_args([*base, "--no-color"]).no_color is True


@pytest.mark.parametrize("isatty", [True, False])
def test_use_plain_when_stdout_not_a_tty(mock_stdout_isatty, isatty):
    mock_stdout_isatty.return_value = isatty
    assert use_plain_cli_output() is not isatty


@pytest.mark.parametrize("nocolor_env_set", [True, False])
def test_use_plain_when_no_color_env_set(monkeypatch, nocolor_env_set):
    if nocolor_env_set:
        monkeypatch.setenv("NO_COLOR", "1")
    assert use_plain_cli_output() is nocolor_env_set


def test_colored_formatter_force_no_color_disables_colors():
    setup_logging(no_color=True)
    handler = logging.getLogger().handlers[0]
    assert handler.formatter.use_colors is False
    assert handler.formatter.force_no_color is True
    assert use_plain_cli_output() is True


@pytest.mark.parametrize("use_ansi", [True, False])
def test_draw_pareto_to_string(use_ansi):
    setup_logging(no_color=not use_ansi)
    df = pd.DataFrame({"tokens/s/user": [1.0, 2.0], "tokens/s/gpu_cluster": [10.0, 20.0]})
    out = draw_pareto_to_string(
        "Test",
        [{"df": df, "label": "a"}],
        highlight={"df": df.head(1), "label": "best"},
    )
    assert (_ESC in out) == use_ansi


def test_power_availability_ignores_unknown_afd_rows():
    best_configs = {
        "agg": pd.DataFrame({"power_w": [400.0]}),
        "afd": pd.DataFrame({"power_w": [float("nan")]}),
    }

    assert _check_power_data_available(best_configs) is True
    assert _check_power_data_available({"afd": best_configs["afd"]}) is False


@pytest.mark.parametrize("use_ansi", [True, False])
def test_log_final_summary(caplog, use_ansi):
    caplog.set_level("INFO")
    setup_logging(no_color=not use_ansi)
    # setup_logging clears root handlers; reattach pytest's capture handler.
    logging.getLogger().addHandler(caplog.handler)

    model_path = "unit-test-model"
    tc = MagicMock()
    tc.primary_model_path = model_path
    tc.is_moe = False
    tc.tpot = 50.0
    tc.request_latency = None
    tc.backend_name = "trtllm"
    tc.total_gpus = 8

    best_row = {
        "backend": "trtllm",
        "tokens/s/gpu": 100.0,
        "tokens/s/user": 50.0,
        "tokens/s/gpu_cluster": 100.0,
        "request_rate": 2.0,
        "ttft": 100.0,
        "request_latency": 200.0,
        "tpot": 10.0,
        "concurrency": 4.0,
        "num_total_gpus": 8,
        "tp": 4,
        "pp": 2,
        "dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "bs": 64,
        "power_w": 400.0,
    }
    best_configs = {"agg": pd.DataFrame([best_row])}
    pareto_df = pd.DataFrame(
        {
            "tokens/s/user": [1.0, 2.0],
            "tokens/s/gpu_cluster": [10.0, 15.0],
        }
    )
    pareto_fronts = {"agg": pareto_df}

    log_final_summary(
        chosen_exp="agg",
        best_throughputs={"agg": 100.0, "disagg": 0.0},
        best_configs=best_configs,
        pareto_fronts=pareto_fronts,
        tasks={"agg": tc},
        mode="default",
        pareto_x_axis={"agg": "tokens/s/user"},
        top_n=1,
    )

    logged = "\n".join(r.message for r in caplog.records)
    assert (_ESC in logged) == use_ansi
    # The help line must match the gpus/worker formula the tables use, cp included.
    assert "gpus/worker = tp * pp * dp * cp = etp * ep * pp for MoE models" in logged
    assert "tp * pp * cp for dense models" in logged

    text = _plot_worker_setup_table(
        "agg",
        best_configs["agg"],
        total_gpus=8,
        tpot_target=50.0,
        top=3,
        is_moe=False,
        request_latency_target=None,
        show_power=True,
    )
    assert (_ESC in text) == use_ansi
    assert "tokens/s/gpu" in text


def test_log_final_summary_no_disagg_results():
    """log_final_summary must not crash when all disagg experiments return no results.

    Regression test for the KeyError: 'disagg' crash that occurs when backend='auto'
    and all disagg experiments yield nothing. merge_experiment_results_by_mode always
    inserts a 'disagg' key into best_configs (possibly empty), but tasks only
    has per-backend keys like 'agg_trtllm'. The guard in the deployment table loop
    must skip 'disagg' rather than crashing.
    """
    tc = MagicMock()
    tc.primary_model_path = "unit-test-model"
    tc.is_moe = False
    tc.tpot = 50.0
    tc.request_latency = None
    tc.backend_name = "trtllm"
    tc.total_gpus = 8

    best_row = {
        "backend": "trtllm",
        "tokens/s/gpu": 100.0,
        "tokens/s/user": 50.0,
        "tokens/s/gpu_cluster": 100.0,
        "request_rate": 2.0,
        "ttft": 100.0,
        "request_latency": 200.0,
        "tpot": 10.0,
        "concurrency": 4.0,
        "num_total_gpus": 8,
        "tp": 4,
        "pp": 2,
        "dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "bs": 64,
        "power_w": 400.0,
    }
    # best_configs has 'agg' (non-empty) and 'disagg' (empty) — as produced by
    # merge_experiment_results_by_mode when all disagg experiments yield nothing.
    best_configs = {
        "agg": pd.DataFrame([best_row]),
        "disagg": pd.DataFrame(),
    }
    # tasks only has per-backend keys; 'disagg' is intentionally absent.
    tasks = {"agg_trtllm": tc, "disagg_trtllm": tc}

    log_final_summary(
        chosen_exp="agg",
        best_throughputs={"agg": 100.0, "disagg": 0.0},
        best_configs=best_configs,
        pareto_fronts={
            "agg": pd.DataFrame({"tokens/s/user": [1.0], "tokens/s/gpu_cluster": [10.0]}),
            "disagg": pd.DataFrame(),
        },
        tasks=tasks,
        mode="default",
        pareto_x_axis={"agg": "tokens/s/user", "disagg": "tokens/s/user"},
        top_n=1,
    )


def test_worker_setup_table_keeps_rows_when_sla_disabled():
    config_df = pd.DataFrame(
        [
            {
                "backend": "trtllm",
                "tokens/s/gpu": 500.0,
                "tokens/s/user": 100.0,
                "request_rate": 3.0,
                "ttft": 100.0,
                "tpot": 10.0,
                "request_latency": 250.0,
                "concurrency": 2.0,
                "num_total_gpus": 2,
                "tp": 2,
                "pp": 1,
                "dp": 1,
                "moe_tp": 1,
                "moe_ep": 1,
                "bs": 64,
            }
        ]
    )

    table = _plot_worker_setup_table(
        "agg",
        config_df,
        total_gpus=2,
        tpot_target=0.0,
        top=1,
        is_moe=False,
        request_latency_target=None,
        show_power=False,
    )

    assert "agg Top Configurations: (Ranked by tokens/s/gpu)" in table
    assert "No configurations for agg met the TPOT constraint" not in table


@pytest.mark.parametrize(
    ("is_moe", "gpus_worker", "parallel"),
    [
        (False, "2 (=1x1x2)", "tp1pp1cp2"),
        (True, "2 (=1x1x1x2)", "tp1pp1dp1cp2etp1ep2"),
    ],
)
def test_agg_worker_setup_table_includes_cp(monkeypatch, is_moe, gpus_worker, parallel):
    """A cp2 agg worker uses tp*pp*dp*cp = 2 GPUs; the table must not show 1."""
    monkeypatch.setenv("NO_COLOR", "1")
    config_df = pd.DataFrame(
        [
            {
                "backend": "sglang",
                "tokens/s/gpu": 500.0,
                "tokens/s/user": 100.0,
                "request_rate": 3.0,
                "ttft": 100.0,
                "tpot": 10.0,
                "request_latency": 250.0,
                "concurrency": 20,
                "num_total_gpus": 2,
                "tp": 1,
                "pp": 1,
                "dp": 1,
                "cp": 2,
                "moe_tp": 1,
                "moe_ep": 2,
                "bs": 20,
            }
        ]
    )

    table = _plot_worker_setup_table(
        "agg",
        config_df,
        total_gpus=8,
        tpot_target=30.0,
        top=1,
        is_moe=is_moe,
        request_latency_target=None,
        show_power=False,
    )

    header, row = (
        [cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("|")
    )
    cells = dict(zip(header, row, strict=True))
    assert cells["gpus/worker"] == gpus_worker
    assert cells["parallel"] == parallel


def test_draw_pareto_plain_output_is_pure_ascii():
    """Ensure piped Pareto chart output is pure ASCII (no mojibake under `cat -v`).

    Prior to this fix, plotext's Unicode box-drawing characters (U+2500-U+257F)
    and block elements (U+2580-U+259F) appeared as M-bM-^T... sequences when
    piped through `cat -v`, breaking CI logs and scripted post-processing.
    """
    setup_logging(no_color=True)
    df = pd.DataFrame({"tokens/s/user": [1.0, 2.0, 3.0], "tokens/s/gpu_cluster": [10.0, 40.0, 90.0]})
    out = draw_pareto_to_string(
        "cat-v test",
        [{"df": df, "label": "series"}],
    )
    non_ascii = [c for c in out if ord(c) > 127]
    assert non_ascii == [], (
        f"Plain output contains non-ASCII characters that would break `cat -v`: "
        f"{[f'U+{ord(c):04X}' for c in set(non_ascii)]}"
    )
