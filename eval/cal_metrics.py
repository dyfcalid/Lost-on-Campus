import argparse
import csv
import json
import os
import sys

import numpy as np
from matplotlib import pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.eval_utils import (
    calculate_distance_to_goal,
    calculate_success_rate,
    detect_oscillation,
    detect_position_loop_in_trajectory,
)

try:
    from IPython import get_ipython
    IN_NOTEBOOK = get_ipython() is not None
except ImportError:
    IN_NOTEBOOK = False


def calculate_init_distance_to_goal(all_init_locations, all_goal_locations):
    init_array = np.asarray(all_init_locations, dtype=np.float32)
    goal_array = np.asarray(all_goal_locations, dtype=np.float32)
    if init_array.shape != goal_array.shape:
        raise ValueError("all_init_locations and all_goal_locations must have the same shape")
    if init_array.ndim != 2:
        raise ValueError("Location arrays must be 2D with shape [N, D]")
    return np.linalg.norm(init_array - goal_array, axis=1).astype(float)


def _safe_float(value):
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(value_float):
        return np.nan
    return value_float


def _coerce_float_array(values):
    values_array = np.asarray(values)
    if np.issubdtype(values_array.dtype, np.number):
        return values_array.astype(float, copy=False)

    values_list = list(values)
    if len(values_list) == 0:
        return np.array([], dtype=float)
    return np.fromiter((_safe_float(value) for value in values_list), dtype=float, count=len(values_list))


def _apply_opt_fallback(base_values, opt_values):
    base = _coerce_float_array(base_values)
    opt = _coerce_float_array(opt_values)
    if len(base) != len(opt):
        raise ValueError("base_values and opt_values must have the same length")

    merged = base.copy()
    valid_opt_mask = np.isfinite(opt)
    merged[valid_opt_mask] = opt[valid_opt_mask]
    return merged, valid_opt_mask


def _merge_min_with_fallback(base_min_values, fallback_values):
    base_min = _coerce_float_array(base_min_values)
    fallback = _coerce_float_array(fallback_values)
    if len(base_min) != len(fallback):
        raise ValueError("base_min_values and fallback_values must have the same length")

    merged = base_min.copy()
    valid_base_mask = np.isfinite(merged)
    valid_fallback_mask = np.isfinite(fallback)
    both_valid_mask = valid_base_mask & valid_fallback_mask
    merged[both_valid_mask] = np.minimum(merged[both_valid_mask], fallback[both_valid_mask])
    merged[~valid_base_mask & valid_fallback_mask] = fallback[~valid_base_mask & valid_fallback_mask]
    return merged


def calculate_trajectory_length_from_points(trajectory, init_location=None):
    points = list(trajectory)
    if init_location is not None:
        points.insert(0, init_location)
    if len(points) < 2:
        return 0.0

    try:
        point_array = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        total_length = 0.0
        prev_point = None
        for point in points:
            try:
                curr_point = np.asarray(point, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                prev_point = None
                continue

            if not np.all(np.isfinite(curr_point)):
                prev_point = None
                continue

            if prev_point is not None and prev_point.shape == curr_point.shape:
                total_length += float(np.linalg.norm(curr_point - prev_point))
            prev_point = curr_point
        return total_length

    if point_array.ndim != 2 or len(point_array) < 2:
        return 0.0

    pair_valid = np.isfinite(point_array[:-1]).all(axis=1) & np.isfinite(point_array[1:]).all(axis=1)
    if not np.any(pair_valid):
        return 0.0

    diffs = point_array[1:] - point_array[:-1]
    return float(np.linalg.norm(diffs[pair_valid], axis=1).sum())


def calculate_avg_weighted_trajectory_length(all_trajectory_lengths, all_init_distance_to_goal):
    all_trajectory_lengths = np.array(all_trajectory_lengths, dtype=float)
    valid_mask = all_init_distance_to_goal > 1e-8
    if not np.any(valid_mask):
        return np.nan
    weighted_lengths = all_trajectory_lengths[valid_mask] / all_init_distance_to_goal[valid_mask]
    return float(np.mean(weighted_lengths))


def calculate_success_stl(all_trajectory_lengths, all_init_distance_to_goal, success_mask, eval_mask=None):
    all_trajectory_lengths = np.array(all_trajectory_lengths, dtype=float)
    all_init_distance_to_goal = np.array(all_init_distance_to_goal, dtype=float)
    success_mask = np.array(success_mask, dtype=bool)

    if eval_mask is None:
        eval_mask = np.ones(len(success_mask), dtype=bool)
    else:
        eval_mask = np.array(eval_mask, dtype=bool)

    if len(all_trajectory_lengths) != len(all_init_distance_to_goal) or len(success_mask) != len(all_trajectory_lengths) or len(eval_mask) != len(all_trajectory_lengths):
        raise ValueError("Inputs for STL must have the same length")

    valid_mask = eval_mask & np.isfinite(all_init_distance_to_goal) & (all_trajectory_lengths > 1e-8)
    if not np.any(valid_mask):
        return np.nan

    safe_denominator = np.maximum(all_trajectory_lengths[valid_mask], all_init_distance_to_goal[valid_mask])
    weighted_success = success_mask[valid_mask].astype(float) * (all_init_distance_to_goal[valid_mask] / safe_denominator)
    return float(np.mean(weighted_success))


def parse_opt_distance_array(all_goal_distance_opt):
    opt_distances = _coerce_float_array(all_goal_distance_opt)
    valid_opt_mask = ~np.isnan(opt_distances)
    return opt_distances, valid_opt_mask


def _format_metric_or_na(value, precision=4, suffix=""):
    if value is None or np.isnan(value):
        return "N/A"
    return f"{value:.{precision}f}{suffix}"


def calculate_masked_average(values, mask):
    values_float = _coerce_float_array(values)
    mask_bool = np.asarray(mask, dtype=bool)
    if len(values_float) != len(mask_bool):
        raise ValueError("values and mask must have the same length")

    valid_mask = mask_bool & np.isfinite(values_float)
    if not np.any(valid_mask):
        return np.nan
    return float(np.mean(values_float[valid_mask]))


def calculate_masked_success_rate(success_mask, eval_mask=None):
    success_mask = np.array(success_mask, dtype=bool)
    if eval_mask is None:
        eval_mask = np.ones(len(success_mask), dtype=bool)
    else:
        eval_mask = np.array(eval_mask, dtype=bool)

    if len(success_mask) != len(eval_mask):
        raise ValueError("success_mask and eval_mask must have the same length")

    total_count = int(np.sum(eval_mask))
    if total_count == 0:
        return np.nan
    success_count = int(np.sum(success_mask & eval_mask))
    return float(success_count / total_count)


def calculate_oracle_success_mask(min_distance_to_goal, threshold):
    min_distance_to_goal = _coerce_float_array(min_distance_to_goal)
    return np.isfinite(min_distance_to_goal) & (min_distance_to_goal <= threshold)


def estimate_vlm_call_count(vllm_outputs):
    if not isinstance(vllm_outputs, list) or len(vllm_outputs) == 0:
        return np.nan

    call_count = 0
    prev_output = None
    for output in vllm_outputs:
        output_text = "" if output is None else str(output).strip()
        if output_text == "":
            continue
        if prev_output is None or output_text != prev_output:
            call_count += 1
        prev_output = output_text

    if call_count == 0:
        return np.nan
    return float(call_count)


def calculate_progress_rate_array(all_init_distance_to_goal, all_end_distance_to_goal, all_trajectory_lengths):
    all_init_distance_to_goal = _coerce_float_array(all_init_distance_to_goal)
    all_end_distance_to_goal = _coerce_float_array(all_end_distance_to_goal)
    all_trajectory_lengths = _coerce_float_array(all_trajectory_lengths)

    if len(all_init_distance_to_goal) != len(all_end_distance_to_goal) or len(all_init_distance_to_goal) != len(all_trajectory_lengths):
        raise ValueError("Inputs for progress rate must have the same length")

    progress_rates = np.full(len(all_init_distance_to_goal), np.nan, dtype=float)
    valid_mask = (all_trajectory_lengths > 1e-8) & np.isfinite(all_init_distance_to_goal) & np.isfinite(all_end_distance_to_goal)
    if np.any(valid_mask):
        progress_rates[valid_mask] = (
            all_init_distance_to_goal[valid_mask] - all_end_distance_to_goal[valid_mask]
        ) / all_trajectory_lengths[valid_mask]

    return progress_rates


def summarize_valid_array(values):
    values = np.array(values, dtype=float)
    valid_values = values[np.isfinite(values)]
    if len(valid_values) == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(valid_values)), float(np.min(valid_values)), float(np.max(valid_values))


def _format_percent_or_na(value, precision=2):
    if value is None or np.isnan(value):
        return "N/A"
    return f"{value:.{precision}%}"


def _format_success_rate_cell(success_count, total_count):
    if total_count == 0:
        return "N/A"
    return f"{success_count / total_count:.2%} ({success_count}/{total_count})"


def _print_aligned_table(header, rows):
    col_widths = [len(str(col)) for col in header]
    for row in rows:
        for idx, cell in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(str(cell)))

    def _format_row(row):
        return " | ".join(str(cell).ljust(col_widths[idx]) for idx, cell in enumerate(row))

    separator = "-+-".join("-" * width for width in col_widths)
    print(_format_row(header))
    print(separator)
    for row in rows:
        print(_format_row(row))


def print_success_rate_table_by_init_distance_bins(
    all_init_distance_to_goal,
    success_2p5_before,
    success_2p5_after,
    success_5_before,
    success_5_after,
    bin_size=5.0,
):
    if len(all_init_distance_to_goal) == 0:
        print("No trajectory data for success-rate table.")
        return
    if bin_size <= 0:
        raise ValueError("bin_size must be > 0")

    max_distance = float(np.max(all_init_distance_to_goal))
    upper_bound = max(bin_size, np.ceil(max_distance / bin_size) * bin_size)
    bin_edges = np.arange(5.0, upper_bound + 1e-8, bin_size)

    bin_labels = []
    bin_masks = []
    for idx in range(len(bin_edges) - 1):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == len(bin_edges) - 2:
            mask = (all_init_distance_to_goal >= low) & (all_init_distance_to_goal <= high)
            label = f"[{low:.0f},{high:.0f}]m"
        else:
            mask = (all_init_distance_to_goal >= low) & (all_init_distance_to_goal < high)
            label = f"[{low:.0f},{high:.0f})m"
        bin_labels.append(label)
        bin_masks.append(mask)

    all_available_mask = np.ones(len(all_init_distance_to_goal), dtype=bool)
    row_configs = [
        ("2.5m", success_2p5_before, all_available_mask),
        ("2.5m (after opt)", success_2p5_after, all_available_mask),
        ("5.0m", success_5_before, all_available_mask),
        ("5.0m (after opt)", success_5_after, all_available_mask),
    ]

    print("Success rate by init distance bins:")
    header = ["Threshold\Distance"] + bin_labels + ["Overall"]
    table_rows = []

    for row_name, success_bool, available_mask in row_configs:
        row_values = [row_name]
        for bin_mask in bin_masks:
            eval_mask = bin_mask & available_mask
            total_count = int(np.sum(eval_mask))
            success_count = int(np.sum(success_bool & eval_mask))
            row_values.append(_format_success_rate_cell(success_count, total_count))
        total_count_all = int(np.sum(available_mask))
        success_count_all = int(np.sum(success_bool & available_mask))
        row_values.append(_format_success_rate_cell(success_count_all, total_count_all))
        table_rows.append(row_values)

    _print_aligned_table(header, table_rows)


def print_compact_summary_table(
    success_2p5_before,
    success_2p5_after,
    success_5_before,
    success_5_after,
    oracle_success_2p5_before,
    oracle_success_2p5_after,
    oracle_success_5_before,
    oracle_success_5_after,
    stl_2p5_before,
    stl_2p5_after,
    stl_5_before,
    stl_5_after,
    avg_dtg_before,
    avg_dtg_after,
    avg_similarity_before,
    avg_similarity_after,
    progress_rate_before,
    progress_rate_after,
    avg_trajectory_length_before,
    avg_trajectory_length_after,
    avg_vlm_calls_before,
    avg_vlm_calls_after,
    avg_action_length_before,
    avg_action_length_after,
):
    sr_2p5_before = calculate_masked_success_rate(success_2p5_before)
    sr_2p5_after = calculate_masked_success_rate(success_2p5_after)
    sr_5_before = calculate_masked_success_rate(success_5_before)
    sr_5_after = calculate_masked_success_rate(success_5_after)
    osr_2p5_before = calculate_masked_success_rate(oracle_success_2p5_before)
    osr_2p5_after = calculate_masked_success_rate(oracle_success_2p5_after)
    osr_5_before = calculate_masked_success_rate(oracle_success_5_before)
    osr_5_after = calculate_masked_success_rate(oracle_success_5_after)

    header = [
        "Setting",
        "SR@2.5",
        "SR@5.0",
        "OSR@2.5",
        "OSR@5.0",
        "STL@2.5",
        "STL@5.0",
        "DTG",
        "Sim",
        "Rate",
        "Traj Len",
        "Calls",
        "Actions",
    ]
    rows = [
        [
            "Before opt",
            _format_percent_or_na(sr_2p5_before),
            _format_percent_or_na(sr_5_before),
            _format_percent_or_na(osr_2p5_before),
            _format_percent_or_na(osr_5_before),
            _format_metric_or_na(stl_2p5_before),
            _format_metric_or_na(stl_5_before),
            _format_metric_or_na(avg_dtg_before, precision=2, suffix="m"),
            _format_metric_or_na(avg_similarity_before),
            _format_metric_or_na(progress_rate_before),
            _format_metric_or_na(avg_trajectory_length_before, precision=4, suffix="m"),
            _format_metric_or_na(avg_vlm_calls_before),
            _format_metric_or_na(avg_action_length_before),
        ],
        [
            "After opt",
            _format_percent_or_na(sr_2p5_after),
            _format_percent_or_na(sr_5_after),
            _format_percent_or_na(osr_2p5_after),
            _format_percent_or_na(osr_5_after),
            _format_metric_or_na(stl_2p5_after),
            _format_metric_or_na(stl_5_after),
            _format_metric_or_na(avg_dtg_after, precision=2, suffix="m"),
            _format_metric_or_na(avg_similarity_after),
            _format_metric_or_na(progress_rate_after),
            _format_metric_or_na(avg_trajectory_length_after, precision=4, suffix="m"),
            _format_metric_or_na(avg_vlm_calls_after),
            _format_metric_or_na(avg_action_length_after),
        ],
    ]

    _print_aligned_table(header, rows)


SUMMARY_COLUMNS = [
    ("sr_2p5", "SR@2.5", "percent"),
    ("sr_5", "SR@5.0", "percent"),
    ("osr_2p5", "OSR@2.5", "percent"),
    ("osr_5", "OSR@5.0", "percent"),
    ("stl_2p5", "STL@2.5", "float"),
    ("stl_5", "STL@5.0", "float"),
    ("avg_dtg", "DTG", "distance"),
    ("avg_similarity", "Sim", "float"),
    ("progress_rate", "Rate", "float"),
    ("avg_trajectory_length", "Traj Len", "distance4"),
    ("avg_vlm_calls", "Calls", "float"),
    ("avg_action_length", "Actions", "float"),
]


def _format_summary_value(value, value_type):
    if value is None or np.isnan(value):
        return "N/A"
    if value_type == "percent":
        return _format_percent_or_na(value)
    if value_type == "distance":
        return _format_metric_or_na(value, precision=2, suffix="m")
    if value_type == "distance4":
        return _format_metric_or_na(value, precision=4, suffix="m")
    return _format_metric_or_na(value)


def _summary_header():
    return [label for _, label, _ in SUMMARY_COLUMNS]


def summary_dict_to_row(summary, prefix_columns=None, use_final=True):
    prefix_columns = prefix_columns or []
    row = list(prefix_columns)
    key_prefix = "after_" if use_final else "before_"
    for metric_key, _, value_type in SUMMARY_COLUMNS:
        row.append(_format_summary_value(summary.get(f"{key_prefix}{metric_key}", np.nan), value_type))
    return row


def _summary_numeric_dict(summary, use_final=True):
    key_prefix = "after_" if use_final else "before_"
    return {
        metric_key: summary.get(f"{key_prefix}{metric_key}", np.nan)
        for metric_key, _, _ in SUMMARY_COLUMNS
    }


def compute_summary_metrics(
    all_final_distance_to_goal,
    all_oracle_min_distance_to_goal,
    all_goal_distance_opt,
    all_final_similarity,
    all_final_similarity_opt,
    all_trajectory_lengths,
    all_action_lengths,
    all_vlm_call_counts,
    all_init_locations,
    all_goal_locations,
):
    all_oracle_min_distance_to_goal = _coerce_float_array(all_oracle_min_distance_to_goal)
    if len(all_oracle_min_distance_to_goal) != len(all_final_distance_to_goal):
        raise ValueError("all_oracle_min_distance_to_goal and all_final_distance_to_goal must have the same length")

    all_init_distance_to_goal = calculate_init_distance_to_goal(all_init_locations, all_goal_locations)
    opt_distances_for_eval, valid_opt_distance_mask = _apply_opt_fallback(all_final_distance_to_goal, all_goal_distance_opt)
    all_final_similarity_opt_for_eval, valid_opt_similarity_mask = _apply_opt_fallback(all_final_similarity, all_final_similarity_opt)
    oracle_min_distance_to_goal_after = _merge_min_with_fallback(all_oracle_min_distance_to_goal, opt_distances_for_eval)

    success_2p5_before = all_final_distance_to_goal <= 2.5
    success_5_before = all_final_distance_to_goal <= 5.0
    success_2p5_after = opt_distances_for_eval <= 2.5
    success_5_after = opt_distances_for_eval <= 5.0
    oracle_success_2p5_before = calculate_oracle_success_mask(all_oracle_min_distance_to_goal, 2.5)
    oracle_success_5_before = calculate_oracle_success_mask(all_oracle_min_distance_to_goal, 5.0)
    oracle_success_2p5_after = calculate_oracle_success_mask(oracle_min_distance_to_goal_after, 2.5)
    oracle_success_5_after = calculate_oracle_success_mask(oracle_min_distance_to_goal_after, 5.0)

    stl_2p5_before = calculate_success_stl(all_trajectory_lengths, all_init_distance_to_goal, success_2p5_before)
    stl_2p5_after = calculate_success_stl(all_trajectory_lengths, all_init_distance_to_goal, success_2p5_after)
    stl_5_before = calculate_success_stl(all_trajectory_lengths, all_init_distance_to_goal, success_5_before)
    stl_5_after = calculate_success_stl(all_trajectory_lengths, all_init_distance_to_goal, success_5_after)

    progress_rate_before = calculate_progress_rate_array(all_init_distance_to_goal, all_final_distance_to_goal, all_trajectory_lengths)
    progress_rate_after = calculate_progress_rate_array(all_init_distance_to_goal, opt_distances_for_eval, all_trajectory_lengths)
    progress_avg_before, progress_min_before, progress_max_before = summarize_valid_array(progress_rate_before)
    progress_avg_after, progress_min_after, progress_max_after = summarize_valid_array(progress_rate_after)

    avg_action_length_before, _, _ = summarize_valid_array(all_action_lengths)
    avg_vlm_calls_before, _, _ = summarize_valid_array(all_vlm_call_counts)
    avg_trajectory_length_before, min_trajectory_length, max_trajectory_length = summarize_valid_array(all_trajectory_lengths)

    avg_dtg_before, min_dtg_before, max_dtg_before = summarize_valid_array(all_final_distance_to_goal)
    avg_dtg_after, min_dtg_after, max_dtg_after = summarize_valid_array(opt_distances_for_eval)
    avg_similarity_before, min_similarity_before, max_similarity_before = summarize_valid_array(all_final_similarity)
    avg_similarity_after, min_similarity_after, max_similarity_after = summarize_valid_array(all_final_similarity_opt_for_eval)

    avg_weighted_trajectory_length = calculate_avg_weighted_trajectory_length(all_trajectory_lengths, all_init_distance_to_goal)

    return {
        "num_trajectories": int(len(all_final_distance_to_goal)),
        "num_opt_distance": int(np.sum(valid_opt_distance_mask)),
        "num_opt_similarity": int(np.sum(valid_opt_similarity_mask)),
        "avg_weighted_trajectory_length": avg_weighted_trajectory_length,
        "before_sr_2p5": calculate_masked_success_rate(success_2p5_before),
        "after_sr_2p5": calculate_masked_success_rate(success_2p5_after),
        "before_sr_5": calculate_masked_success_rate(success_5_before),
        "after_sr_5": calculate_masked_success_rate(success_5_after),
        "before_osr_2p5": calculate_masked_success_rate(oracle_success_2p5_before),
        "after_osr_2p5": calculate_masked_success_rate(oracle_success_2p5_after),
        "before_osr_5": calculate_masked_success_rate(oracle_success_5_before),
        "after_osr_5": calculate_masked_success_rate(oracle_success_5_after),
        "before_stl_2p5": stl_2p5_before,
        "after_stl_2p5": stl_2p5_after,
        "before_stl_5": stl_5_before,
        "after_stl_5": stl_5_after,
        "before_avg_dtg": avg_dtg_before,
        "after_avg_dtg": avg_dtg_after,
        "before_avg_similarity": avg_similarity_before,
        "after_avg_similarity": avg_similarity_after,
        "before_progress_rate": progress_avg_before,
        "after_progress_rate": progress_avg_after,
        "before_progress_min": progress_min_before,
        "before_progress_max": progress_max_before,
        "after_progress_min": progress_min_after,
        "after_progress_max": progress_max_after,
        "before_avg_trajectory_length": avg_trajectory_length_before,
        "after_avg_trajectory_length": avg_trajectory_length_before,
        "before_avg_vlm_calls": avg_vlm_calls_before,
        "after_avg_vlm_calls": avg_vlm_calls_before,
        "before_avg_action_length": avg_action_length_before,
        "after_avg_action_length": avg_action_length_before,
        "min_trajectory_length": min_trajectory_length,
        "max_trajectory_length": max_trajectory_length,
        "min_dtg_before": min_dtg_before,
        "max_dtg_before": max_dtg_before,
        "min_dtg_after": min_dtg_after,
        "max_dtg_after": max_dtg_after,
        "min_similarity_before": min_similarity_before,
        "max_similarity_before": max_similarity_before,
        "min_similarity_after": min_similarity_after,
        "max_similarity_after": max_similarity_after,
        "success_2p5_before": success_2p5_before,
        "success_2p5_after": success_2p5_after,
        "success_5_before": success_5_before,
        "success_5_after": success_5_after,
        "oracle_success_2p5_before": oracle_success_2p5_before,
        "oracle_success_2p5_after": oracle_success_2p5_after,
        "oracle_success_5_before": oracle_success_5_before,
        "oracle_success_5_after": oracle_success_5_after,
        "all_init_distance_to_goal": all_init_distance_to_goal,
        "opt_distances_for_eval": opt_distances_for_eval,
        "oracle_min_distance_to_goal_after": oracle_min_distance_to_goal_after,
        "all_final_similarity_opt_for_eval": all_final_similarity_opt_for_eval,
    }


def save_summary_outputs(summary, output_dir, summary_prefix="summary"):
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f"{summary_prefix}_table.csv")
    json_path = os.path.join(output_dir, f"{summary_prefix}_metrics.json")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["Setting"] + _summary_header()
        writer.writerow(header)
        writer.writerow(["Before opt"] + summary_dict_to_row(summary, use_final=False))
        writer.writerow(["After opt"] + summary_dict_to_row(summary, use_final=True))

    json_payload = {}
    for key, value in summary.items():
        if key in {
            "success_2p5_before",
            "success_2p5_after",
            "success_5_before",
            "success_5_after",
            "oracle_success_2p5_before",
            "oracle_success_2p5_after",
            "oracle_success_5_before",
            "oracle_success_5_after",
            "all_init_distance_to_goal",
            "opt_distances_for_eval",
            "oracle_min_distance_to_goal_after",
            "all_final_similarity_opt_for_eval",
        }:
            continue
        if isinstance(value, np.ndarray):
            json_payload[key] = value.tolist()
        elif isinstance(value, np.generic):
            json_payload[key] = value.item()
        else:
            json_payload[key] = value
    with open(json_path, "w") as f:
        json.dump(json_payload, f, indent=2)

    print(f"Saved summary table to {csv_path}")
    print(f"Saved summary metrics to {json_path}")


def plot_distance_to_goal_distribution(all_distance_to_goal, output_dir):
    if not IN_NOTEBOOK:
        os.makedirs(output_dir, exist_ok=True)
    
    mean_dist = np.mean(all_distance_to_goal)
    plt.figure(figsize=(10, 6))

    max_dist = np.max(all_distance_to_goal)
    min_dist = np.min(all_distance_to_goal)
    bins = min(int(max_dist), 100)  
    plt.hist(all_distance_to_goal, bins=bins, color='skyblue', edgecolor='black', alpha=0.7, label='Frequency')
    plt.axvline(mean_dist, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_dist:.2f}m')
    plt.axvline(min_dist, color='purple', linestyle='dashed', linewidth=2, label=f'Min: {min_dist:.2f}m')
    plt.axvline(max_dist, color='orange', linestyle='dashed', linewidth=2, label=f'Max: {max_dist:.2f}m')
    plt.title('Distribution of Final Distance to Goal')
    plt.xlabel('Distance to Goal (m)')
    plt.ylabel('Count (Number of Trajectories)')
    plt.legend()
    plt.grid(axis='y', alpha=0.5)
    if not IN_NOTEBOOK:
        save_path = os.path.join(output_dir, "distance_distribution.png")
        plt.savefig(save_path)
        print(f"Distribution plot saved to {save_path}")
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.close()


def action_analysis(all_action_history,action_types=None):
    if action_types is None:
        action_types = set()
        for ac_his in all_action_history:
            for ac in ac_his:
                action_types.add(ac)
        print(action_types)
        action_types = list(action_types)

    # count of each action type
    action_counts = {ac: 0 for ac in action_types}
    for ac_his in all_action_history:
        for ac in ac_his:
            if ac in action_types:
                action_counts[ac] += 1

    print(action_counts)
    # plot the distribution of action counts,marked the value of each action on the bar
    plt.bar(action_counts.keys(), action_counts.values())
    for i, v in enumerate(action_counts.values()):
        plt.text(i, v, str(v), ha='center', va='bottom')
    # plt.savefig('plots/action_counts.png')


def SR_on_dis_level(all_final_distance_to_goal, all_goal_uids, all_init_uids, all_trajectories, all_goal_locations, all_init_locations, threshold=2.0):

    level_list = ['5.0','10.0','20.0','1000']
    all_init_distance_to_goal = []
    for init_location, goal_location in zip(all_init_locations, all_goal_locations):
        init_distance_to_goal = float(np.linalg.norm(np.array(init_location, dtype=np.float32) - np.array(goal_location, dtype=np.float32)))
        all_init_distance_to_goal.append(init_distance_to_goal)
    all_init_distance_to_goal = np.array(all_init_distance_to_goal)
    used_ids = []
    level_trajs_cnt,fail_trajs_cnt, success_trajs_cnt = [],[],[]
    for level in level_list:
        level_float = float(level)
        selected_ids = []
        for ids in range(len(all_init_distance_to_goal)):
            if all_init_distance_to_goal[ids] <= level_float and ids not in used_ids:
                selected_ids.append(True)
                used_ids.append(ids)
            else:
                selected_ids.append(False)

        print(f"Success rate on {level}m  Number of trajectories: {sum(selected_ids)}")
        print(f"Number of trajectories: {len(all_final_distance_to_goal[selected_ids])}")
        fail_bool, success_bool = success_rate_analysis(all_final_distance_to_goal[selected_ids], all_goal_uids[selected_ids], all_init_uids[selected_ids], all_trajectories[selected_ids], all_goal_locations[selected_ids], all_init_locations[selected_ids], threshold,True)
        level_trajs_cnt.append(sum(selected_ids))
        fail_trajs_cnt.append(sum(fail_bool))
        success_trajs_cnt.append(sum(success_bool))
        print("--------------------------------")
    return level_trajs_cnt,fail_trajs_cnt,success_trajs_cnt


def load_trajectory_data(traj_json_dir):
    traj_json_files = []
    for sub_fl in os.listdir(traj_json_dir):
        sub_fl_path = os.path.join(traj_json_dir, sub_fl)
        if os.path.isdir(sub_fl_path):
            traj_json_files.extend([os.path.join(sub_fl_path, f) for f in os.listdir(sub_fl_path) if f.endswith(".json")])
    print("Total number of traj json files: ", len(traj_json_files))
    return traj_json_files


def detect_oscillation_analysis(all_actions, window=8, min_steps=4):

    oscillation_cnts = np.array(
    [detect_oscillation(actions,window=window, min_steps=min_steps)
        for actions in all_actions],
    dtype=int
    )
    print("Number of oscillations: ", oscillation_cnts.sum())
    oscillation_cases_cnt = 0
    for i in range(len(oscillation_cnts)):
        if oscillation_cnts[i] > 0:
            oscillation_cases_cnt += 1
    print("Number of cases with oscillations: ", oscillation_cases_cnt)
    # plot the distribution of oscillation counts
    bins = int(np.max(oscillation_cnts)) + 1
    bins_cnts = np.zeros(bins)
    for i in range(len(oscillation_cnts)):
        bins_cnts[oscillation_cnts[i]] += 1
    # print(bins_cnts)
    # plot the distribution of oscillation counts
    plt.bar(range(len(bins_cnts)), bins_cnts)
    return oscillation_cnts


def detect_position_loop_analysis(all_trajectories, threshold=2.0, window=8, min_steps=4):
    loop_cnts = np.array(
    [detect_position_loop_in_trajectory(traj, threshold=2, window=8, min_steps=min_steps)
        for traj in all_trajectories],
    dtype=int
    )
    print("Number of loops: ", loop_cnts.sum())
    loop_cases_cnt = 0
    for i in range(len(loop_cnts)):
        if loop_cnts[i] > 0:
            loop_cases_cnt += 1
    print("Number of cases with loops: ", loop_cases_cnt)
    # plot the distribution of loop counts
    bins = int(np.max(loop_cnts)) + 1
    bins_cnts = np.zeros(bins)
    for i in range(len(loop_cnts)):
        bins_cnts[loop_cnts[i]] += 1
    # print(bins_cnts)
    # plot the distribution of loop counts
    plt.bar(range(len(bins_cnts)), bins_cnts)
    plt.show()
    return loop_cnts, loop_cases_cnt


def extract_trajectory_data(traj_json_files,filter_closed_to_goal=False,filter_threshold=2.0):
    all_trajectories, all_goal_locations,all_init_locations,all_final_distance_to_goal,all_action_history = [], [], [], [], []
    all_oracle_min_distance_to_goal = []
    all_goal_distance_opt = []
    all_final_similarity = []
    all_final_similarity_opt = []
    all_trajectory_lengths = []
    all_action_lengths = []
    all_vlm_call_counts = []
    all_goal_uids, all_init_uids = [], []
    for traj_json_file in traj_json_files:

        with open(os.path.join(traj_json_file), "r") as f:
            traj_data = json.load(f)
            assert len(traj_data["trajectory"]) > 0, f"Trajectory is empty for {traj_json_file}"
            if filter_closed_to_goal:
                init_distance_to_goal = float(np.linalg.norm(np.array(traj_data["init_location"], dtype=np.float32) - np.array(traj_data["goal_location"], dtype=np.float32)))
                if init_distance_to_goal <= filter_threshold:
                    print(f"Skipping trajectory {traj_json_file} (Init2Goal distance {init_distance_to_goal:.2f}m < threshold {filter_threshold}m)")
                    continue

            vlm_call_count = traj_data.get("vlm_call_count", None)
            if vlm_call_count is not None:
                vlm_call_count = _safe_float(vlm_call_count)
            else:
                vlm_call_count = estimate_vlm_call_count(traj_data.get("vllm_outputs", []))
                
            if vlm_call_count == 0 or np.isnan(vlm_call_count):
                print(f"Skipping trajectory {traj_json_file} (vlm_call_count is 0 or missing)")
                continue

            all_goal_uids.append(traj_json_file.replace("/trajectory.json", "").split("_")[-1])
            all_init_uids.append(traj_json_file.replace("/trajectory.json", "").split("_")[-2])
            all_goal_locations.append(np.asarray(traj_data["goal_location"], dtype=np.float32))
            all_init_locations.append(np.asarray(traj_data["init_location"], dtype=np.float32))
            all_action_history.append(traj_data.get("actions", []))

            action_length = len(traj_data["actions"]) if isinstance(traj_data.get("actions"), list) else len(traj_data["trajectory"])
            all_action_lengths.append(float(action_length))

            traj_length = traj_data.get("traj_length", None)
            if traj_length is not None:
                try:
                    traj_length = float(traj_length)
                except (TypeError, ValueError):
                    traj_length = None
            if traj_length is None or not np.isfinite(traj_length):
                traj_length = calculate_trajectory_length_from_points(traj_data["trajectory"], traj_data.get("init_location"))
            all_trajectory_lengths.append(float(traj_length))

            all_vlm_call_counts.append(vlm_call_count)
            
            goal_distances = traj_data.get("goal_distances", [])
            goal_distance_history = _coerce_float_array(goal_distances) if isinstance(goal_distances, list) else np.array([], dtype=float)

            # extract final distance to goal
            final_distance_to_goal = (
                calculate_distance_to_goal(traj_data["trajectory"], traj_data["goal_location"])
                if len(goal_distance_history) == 0
                else goal_distance_history[-1]
            )
            final_distance_to_goal = _safe_float(final_distance_to_goal)
            all_final_distance_to_goal.append(final_distance_to_goal)

            finite_goal_distances = goal_distance_history[np.isfinite(goal_distance_history)]
            if np.isfinite(final_distance_to_goal):
                oracle_min_distance_to_goal = min(
                    float(final_distance_to_goal),
                    float(np.min(finite_goal_distances)) if len(finite_goal_distances) > 0 else float(final_distance_to_goal),
                )
            elif len(finite_goal_distances) > 0:
                oracle_min_distance_to_goal = float(np.min(finite_goal_distances))
            else:
                oracle_min_distance_to_goal = np.nan
            all_oracle_min_distance_to_goal.append(oracle_min_distance_to_goal)
            
            # extract optimized distance to goal (if available)
            all_goal_distance_opt.append(_safe_float(traj_data.get("goal_distance_opt", np.nan)))

            # extract final similarity score (before pose optimization)
            final_similarity = traj_data.get("final_similarity", None)
            if final_similarity is None:
                similarity_scores = traj_data.get("similarity_scores", traj_data.get("goal_similarities", []))
                if isinstance(similarity_scores, list) and len(similarity_scores) > 0:
                    final_similarity = similarity_scores[-1]
            all_final_similarity.append(_safe_float(final_similarity))

            # extract optimized similarity score (if available)
            final_similarity_opt = traj_data.get("final_similarity_opt", None)
            all_final_similarity_opt.append(_safe_float(final_similarity_opt))
            
            all_trajectories.append(traj_data["trajectory"])
    
    assert len(all_final_distance_to_goal) == len(all_oracle_min_distance_to_goal) == len(all_trajectories) == len(all_goal_locations) == len(all_init_locations) == len(all_goal_uids) == len(all_init_uids) == len(all_action_history) == len(all_goal_distance_opt) == len(all_final_similarity) == len(all_final_similarity_opt) == len(all_trajectory_lengths) == len(all_action_lengths) == len(all_vlm_call_counts),\
        print(len(all_final_distance_to_goal),len(all_oracle_min_distance_to_goal),len(all_trajectories),len(all_goal_locations),len(all_init_locations),len(all_goal_uids),len(all_init_uids),len(all_action_history),len(all_goal_distance_opt),len(all_final_similarity),len(all_final_similarity_opt),len(all_trajectory_lengths),len(all_action_lengths),len(all_vlm_call_counts))

    return (np.asarray(all_final_distance_to_goal, dtype=float), 
        np.asarray(all_oracle_min_distance_to_goal, dtype=float),
        np.array(all_trajectories, dtype=object), 
        np.asarray(all_goal_locations, dtype=np.float32), 
        np.asarray(all_init_locations, dtype=np.float32), 
        np.asarray(all_goal_uids, dtype=str), 
        np.asarray(all_init_uids, dtype=str), 
        np.array(all_action_history, dtype=object),
        np.asarray(all_goal_distance_opt, dtype=float),
        np.asarray(all_final_similarity, dtype=float),
        np.asarray(all_final_similarity_opt, dtype=float),
        np.asarray(all_trajectory_lengths, dtype=float),
        np.asarray(all_action_lengths, dtype=float),
        np.asarray(all_vlm_call_counts, dtype=float))


def success_rate_analysis(all_final_distance_to_goal, all_goal_uids, all_init_uids, all_trajectories, all_goal_locations, all_init_locations, threshold=2.0, print_fail=False):
    if len(all_final_distance_to_goal) == 0:
        print("Empty!")
        return np.array([]),np.array([])
    success_rate, success_bool = calculate_success_rate(all_final_distance_to_goal, threshold)
    all_success_goal_uids = all_goal_uids[success_bool]
    all_success_init_uids = all_init_uids[success_bool]
    all_success_trajectories = all_trajectories[success_bool]
    all_success_init_locations = all_init_locations[success_bool]
    all_success_goal_locations = all_goal_locations[success_bool]
    all_success_final_distance_to_goal = all_final_distance_to_goal[success_bool]
    print("Success rate: ", success_rate)
    for i, (init_uid, goal_uid) in enumerate(zip(all_success_init_uids, all_success_goal_uids)):
        final_distance_to_goal = all_success_final_distance_to_goal[i]
        init_distance_to_goal = float(np.linalg.norm(np.array(all_success_init_locations[i], dtype=np.float32) - np.array(all_success_goal_locations[i], dtype=np.float32)))
        print(f"Init UID: {init_uid}, Goal UID: {goal_uid} Final Distance: {final_distance_to_goal:.2f}m, Init2Goal Distance: {init_distance_to_goal:.2f}m Trajectory Length: {len(all_success_trajectories[i])-1} steps")
    fail_bool = ~success_bool
    if print_fail:
        print("================= Fail cases =================\n")
        all_fail_goal_uids = all_goal_uids[fail_bool]
        all_fail_init_uids = all_init_uids[fail_bool]
        all_fail_trajectories = all_trajectories[fail_bool]
        all_fail_init_locations = all_init_locations[fail_bool]
        all_fail_goal_locations = all_goal_locations[fail_bool]
        all_fail_final_distance_to_goal = all_final_distance_to_goal[fail_bool]
        for i, (init_uid, goal_uid) in enumerate(zip(all_fail_init_uids, all_fail_goal_uids)):
            final_distance_to_goal = all_fail_final_distance_to_goal[i]
            init_distance_to_goal = float(np.linalg.norm(np.array(all_fail_init_locations[i], dtype=np.float32) - np.array(all_fail_goal_locations[i], dtype=np.float32)))
            print(f"Init UID: {init_uid}, Goal UID: {goal_uid} Final Distance: {final_distance_to_goal:.2f}m, Init2Goal Distance: {init_distance_to_goal:.2f}m Trajectory Length: {len(all_fail_trajectories[i])-1} steps")
        print("================= End of fail cases =================\n")
    return fail_bool, success_bool


def success_rate_analysis_with_opt(all_final_distance_to_goal, all_goal_distance_opt, all_goal_uids, all_init_uids, all_trajectories, all_goal_locations, all_init_locations, threshold=2.0, print_fail=False):
    if len(all_final_distance_to_goal) == 0:
        print("Empty!")
        return np.array([]),np.array([])

    all_goal_distance_opt = _coerce_float_array(all_goal_distance_opt)
    _, valid_opt_mask = parse_opt_distance_array(all_goal_distance_opt)
    
    # ========== Success rate before pose optimization ==========
    # print("-" * 60)
    # print("BEFORE Pose Optimization:")
    # print("-" * 60)
    success_rate_before, success_bool_before = calculate_success_rate(all_final_distance_to_goal, threshold)
    print(f"Success rate: {success_rate_before:.2%} ({int(success_rate_before * len(all_final_distance_to_goal))}/{len(all_final_distance_to_goal)})")
    
    all_success_goal_uids = all_goal_uids[success_bool_before]
    all_success_init_uids = all_init_uids[success_bool_before]
    all_success_trajectories = all_trajectories[success_bool_before]
    all_success_init_locations = all_init_locations[success_bool_before]
    all_success_goal_locations = all_goal_locations[success_bool_before]
    all_success_final_distance_to_goal = all_final_distance_to_goal[success_bool_before]
    
    for i, (init_uid, goal_uid) in enumerate(zip(all_success_init_uids, all_success_goal_uids)):
        final_distance_to_goal = all_success_final_distance_to_goal[i]
        init_distance_to_goal = float(np.linalg.norm(np.array(all_success_init_locations[i], dtype=np.float32) - np.array(all_success_goal_locations[i], dtype=np.float32)))
        print(f"  Init UID: {init_uid}, Goal UID: {goal_uid} Final Distance: {final_distance_to_goal:.2f}m, Init2Goal Distance: {init_distance_to_goal:.2f}m Trajectory Length: {len(all_success_trajectories[i])-1} steps")
    
    fail_bool_before = ~success_bool_before
    
    # ========== Success rate after pose optimization ==========
    # Keep full-data denominator: if optimized distance is missing, fallback to pre-opt distance.
    distances_after_opt, _ = _apply_opt_fallback(all_final_distance_to_goal, all_goal_distance_opt)

    print("\n" + "-" * 60)
    print("AFTER Pose Optimization:")
    print("-" * 60)
    print(
        f"full sample: {len(distances_after_opt)}, opt={int(np.sum(valid_opt_mask))}, fallback={len(distances_after_opt) - int(np.sum(valid_opt_mask))}"
    )

    success_rate_after, success_bool_after = calculate_success_rate(distances_after_opt, threshold)
    print(f"Success rate: {success_rate_after:.2%} ({int(success_rate_after * len(distances_after_opt))}/{len(distances_after_opt)})")

    # Successful cases
    all_success_goal_uids_after = all_goal_uids[success_bool_after]
    all_success_init_uids_after = all_init_uids[success_bool_after]
    all_success_trajectories_after = all_trajectories[success_bool_after]
    all_success_init_locations_after = all_init_locations[success_bool_after]
    all_success_goal_locations_after = all_goal_locations[success_bool_after]
    all_success_final_distance_after_opt = distances_after_opt[success_bool_after]

    for i, (init_uid, goal_uid) in enumerate(zip(all_success_init_uids_after, all_success_goal_uids_after)):
        final_distance = all_success_final_distance_after_opt[i]
        init_distance_to_goal = float(np.linalg.norm(np.array(all_success_init_locations_after[i], dtype=np.float32) - np.array(all_success_goal_locations_after[i], dtype=np.float32)))
        print(f"  Init UID: {init_uid}, Goal UID: {goal_uid} Final Distance: {final_distance:.2f}m, Init2Goal Distance: {init_distance_to_goal:.2f}m Trajectory Length: {len(all_success_trajectories_after[i])-1} steps")

    # ========== Improvement Analysis ==========
    print("\n" + "-" * 60)
    print("Improvement Analysis:")
    print("-" * 60)

    # Calculate cases that changed from failure to success
    newly_success = (~success_bool_before) & success_bool_after
    newly_success_count = newly_success.sum()

    # Calculate cases that changed from success to failure (should not happen)
    newly_fail = success_bool_before & (~success_bool_after)
    newly_fail_count = newly_fail.sum()

    print(f"Cases improved from FAIL to SUCCESS: {newly_success_count}")
    if newly_success_count > 0:
        for idx in np.where(newly_success)[0]:
            dist_before = all_final_distance_to_goal[idx]
            dist_after = distances_after_opt[idx]
            print(f"  {all_init_uids[idx]} -> {all_goal_uids[idx]}: {dist_before:.2f}m -> {dist_after:.2f}m (Δ={dist_before-dist_after:.2f}m)")

    if newly_fail_count > 0:
        print(f"\nCases degraded from SUCCESS to FAIL: {newly_fail_count}")
        for idx in np.where(newly_fail)[0]:
            dist_before = all_final_distance_to_goal[idx]
            dist_after = distances_after_opt[idx]
            print(f"  {all_init_uids[idx]} -> {all_goal_uids[idx]}: {dist_before:.2f}m -> {dist_after:.2f}m (Δ={dist_before-dist_after:.2f}m)")

    print(f"\nSuccess rate improvement: {success_rate_before:.2%} -> {success_rate_after:.2%} (Δ={success_rate_after-success_rate_before:.2%})")

    fail_bool_after = ~success_bool_after
    
    # ========== Fail cases analysis ==========
    if print_fail:
        print("\n" + "-" * 60)
        print("FAIL cases (Before Pose Optimization):")
        print("-" * 60)
        all_fail_goal_uids = all_goal_uids[fail_bool_before]
        all_fail_init_uids = all_init_uids[fail_bool_before]
        all_fail_trajectories = all_trajectories[fail_bool_before]
        all_fail_init_locations = all_init_locations[fail_bool_before]
        all_fail_goal_locations = all_goal_locations[fail_bool_before]
        all_fail_final_distance_to_goal = all_final_distance_to_goal[fail_bool_before]
        for i, (init_uid, goal_uid) in enumerate(zip(all_fail_init_uids, all_fail_goal_uids)):
            final_distance_to_goal = all_fail_final_distance_to_goal[i]
            init_distance_to_goal = float(np.linalg.norm(np.array(all_fail_init_locations[i], dtype=np.float32) - np.array(all_fail_goal_locations[i], dtype=np.float32)))
            print(f"  Init UID: {init_uid}, Goal UID: {goal_uid} Final Distance: {final_distance_to_goal:.2f}m, Init2Goal Distance: {init_distance_to_goal:.2f}m Trajectory Length: {len(all_fail_trajectories[i])-1} steps")
    
    return fail_bool_before, success_bool_before


def similarity_analysis_with_opt(all_final_similarity, all_final_similarity_opt):
    all_final_similarity = _coerce_float_array(all_final_similarity)
    all_final_similarity_opt = _coerce_float_array(all_final_similarity_opt)
    all_final_similarity_opt_for_eval, valid_opt_mask = _apply_opt_fallback(all_final_similarity, all_final_similarity_opt)

    mean_before, min_before, max_before = summarize_valid_array(all_final_similarity)
    if np.isnan(mean_before):
        print("No similarity data found in trajectory files.")
        return

    print(f"Average similarity: {mean_before:.4f}")
    print(f"Min similarity: {min_before:.4f}, Max similarity: {max_before:.4f}")

    mean_after, min_after, max_after = summarize_valid_array(all_final_similarity_opt_for_eval)
    if np.isnan(mean_after):
        print("No post-optimization similarity data found.")
        return

    print(f"Average similarity (after opt): {mean_after:.4f}")
    print(f"Min similarity (after opt): {min_after:.4f}, Max similarity (after opt): {max_after:.4f}")

    # paired_improvements = []
    # for sim_before, sim_after in zip(all_final_similarity, all_final_similarity_opt):
    #     if sim_before is not None and sim_after is not None:
    #         paired_improvements.append(float(sim_after) - float(sim_before))

    # if len(paired_improvements) > 0:
    #     paired_improvements = np.array(paired_improvements, dtype=float)
    #     improved_cases = int(np.sum(paired_improvements > 0))
    #     degraded_cases = int(np.sum(paired_improvements < 0))
    #     unchanged_cases = int(np.sum(np.isclose(paired_improvements, 0.0)))
    #     print(f"Average similarity improvement (after-before): {np.mean(paired_improvements):.4f}")
    #     print(f"Improved / Degraded / Unchanged: {improved_cases}/{degraded_cases}/{unchanged_cases}")


def main():
    parser = argparse.ArgumentParser(description="Calculate metrics")
    parser.add_argument("--traj_json_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--distance_bin_size", type=float, default=5.0)
    parser.add_argument("--save_summary", action="store_true", help="Save single-run summary table and metrics.")
    args = parser.parse_args()

    if args.traj_json_dir is None:
        raise ValueError("--traj_json_dir is required")

    traj_json_files = load_trajectory_data(args.traj_json_dir)
    (
        all_final_distance_to_goal,
        all_oracle_min_distance_to_goal,
        all_trajectories,
        all_goal_locations,
        all_init_locations,
        all_goal_uids,
        all_init_uids,
        all_action_history,
        all_goal_distance_opt,
        all_final_similarity,
        all_final_similarity_opt,
        all_trajectory_lengths,
        all_action_lengths,
        all_vlm_call_counts,
    ) = extract_trajectory_data(
        traj_json_files,
        filter_closed_to_goal=True,
    )

    success_rate_analysis_with_opt(all_final_distance_to_goal, all_goal_distance_opt, all_goal_uids, all_init_uids, all_trajectories, all_goal_locations, all_init_locations, threshold=2.5)
    print("\n" + "="*100 + "\n")
    success_rate_analysis_with_opt(all_final_distance_to_goal, all_goal_distance_opt, all_goal_uids, all_init_uids, all_trajectories, all_goal_locations, all_init_locations, threshold=5.0)
    print("\n" + "="*100 + "\n")

    summary = compute_summary_metrics(
        all_final_distance_to_goal,
        all_oracle_min_distance_to_goal,
        all_goal_distance_opt,
        all_final_similarity,
        all_final_similarity_opt,
        all_trajectory_lengths,
        all_action_lengths,
        all_vlm_call_counts,
        all_init_locations,
        all_goal_locations,
    )

    all_init_distance_to_goal = summary["all_init_distance_to_goal"]
    avg_weighted_trajectory_length = summary["avg_weighted_trajectory_length"]
    all_final_similarity_opt_for_eval = summary["all_final_similarity_opt_for_eval"]
    success_2p5_before = summary["success_2p5_before"]
    success_2p5_after = summary["success_2p5_after"]
    success_5_before = summary["success_5_before"]
    success_5_after = summary["success_5_after"]
    oracle_success_2p5_before = summary["oracle_success_2p5_before"]
    oracle_success_2p5_after = summary["oracle_success_2p5_after"]
    oracle_success_5_before = summary["oracle_success_5_before"]
    oracle_success_5_after = summary["oracle_success_5_after"]
    valid_opt_mask = np.isfinite(all_goal_distance_opt)

    print(f"Average action length: {_format_metric_or_na(summary['before_avg_action_length'])}")
    print(f"Average VLM calls: {_format_metric_or_na(summary['before_avg_vlm_calls'])}")
    print(f"Average trajectory length: {_format_metric_or_na(summary['before_avg_trajectory_length'], precision=4, suffix='m')}")
    print(f"Min trajectory length: {_format_metric_or_na(summary['min_trajectory_length'], precision=4, suffix='m')}")
    print(f"Max trajectory length: {_format_metric_or_na(summary['max_trajectory_length'], precision=4, suffix='m')}")
    if np.isnan(avg_weighted_trajectory_length):
        print("Average weighted trajectory length (trajectory_length / init_distance_to_goal): N/A")
    else:
        print(
            "Average weighted trajectory length (trajectory_length / init_distance_to_goal): "
            f"{avg_weighted_trajectory_length:.4f}"
        )
    print("STL (Success weighted by Trajectory Length):")
    print(f"  2.5m threshold: {_format_metric_or_na(summary['before_stl_2p5'])}")
    print(f"  2.5m threshold (after opt): {_format_metric_or_na(summary['after_stl_2p5'])}")
    print(f"  5.0m threshold: {_format_metric_or_na(summary['before_stl_5'])}")
    print(f"  5.0m threshold (after opt): {_format_metric_or_na(summary['after_stl_5'])}")
    print("OSR (Oracle Success Rate):")
    print(f"  2.5m threshold: {_format_percent_or_na(summary['before_osr_2p5'])}")
    print(f"  2.5m threshold (after opt): {_format_percent_or_na(summary['after_osr_2p5'])}")
    print(f"  5.0m threshold: {_format_percent_or_na(summary['before_osr_5'])}")
    print(f"  5.0m threshold (after opt): {_format_percent_or_na(summary['after_osr_5'])}")
    print("Progress Rate ((d_start - d_end) / trajectory_length):")
    print(f"  Average: {_format_metric_or_na(summary['before_progress_rate'])}")
    print(f"  Min: {_format_metric_or_na(summary['before_progress_min'])}, Max: {_format_metric_or_na(summary['before_progress_max'])}")
    print(f"  Average (after opt): {_format_metric_or_na(summary['after_progress_rate'])}")
    print(f"  Min (after opt): {_format_metric_or_na(summary['after_progress_min'])}, Max (after opt): {_format_metric_or_na(summary['after_progress_max'])}")
    
    print("-"*100)

    print(f"Average distance to goal: {summary['before_avg_dtg']:.2f}m")
    print(f"Min distance to goal: {summary['min_dtg_before']:.2f}m, Max distance to goal: {summary['max_dtg_before']:.2f}m")
    
    print(f"Average distance to goal (after opt): {summary['after_avg_dtg']:.2f}m")
    print(f"Min distance to goal (after opt): {summary['min_dtg_after']:.2f}m, Max distance to goal (after opt): {summary['max_dtg_after']:.2f}m")

    # print("Average distance to goal (success-only):")
    # print(f"  2.5m threshold: {_format_metric_or_na(avg_distance_success_2p5_before, precision=2, suffix='m')}")
    # print(f"  2.5m threshold (after opt): {_format_metric_or_na(avg_distance_success_2p5_after, precision=2, suffix='m')}")
    # print(f"  5.0m threshold: {_format_metric_or_na(avg_distance_success_5_before, precision=2, suffix='m')}")
    # print(f"  5.0m threshold (after opt): {_format_metric_or_na(avg_distance_success_5_after, precision=2, suffix='m')}")
    
    print("-"*100)
    similarity_analysis_with_opt(all_final_similarity, all_final_similarity_opt)
    # print("Average similarity (success-only):")
    # print(f"  2.5m threshold: {_format_metric_or_na(avg_similarity_success_2p5_before)}")
    # print(f"  2.5m threshold (after opt): {_format_metric_or_na(avg_similarity_success_2p5_after)}")
    # print(f"  5.0m threshold: {_format_metric_or_na(avg_similarity_success_5_before)}")
    # print(f"  5.0m threshold (after opt): {_format_metric_or_na(avg_similarity_success_5_after)}")
    
    print("-"*100)
    print(
        f"[full sample: {len(all_final_similarity_opt_for_eval)}, "
        f"opt={int(np.sum(valid_opt_mask))}, fallback={len(all_final_similarity_opt_for_eval) - int(np.sum(valid_opt_mask))}]"
    )
    print_success_rate_table_by_init_distance_bins(
        all_init_distance_to_goal,
        success_2p5_before,
        success_2p5_after,
        success_5_before,
        success_5_after,
        bin_size=args.distance_bin_size,
    )
    
    # # plot the distribution of distance to goal
    # plot_distance_to_goal_distribution(all_final_distance_to_goal, args.output_dir)

    print('\n' + "="*100)
    print("Summary Table")
    print("="*100)
    print_compact_summary_table(
        success_2p5_before,
        success_2p5_after,
        success_5_before,
        success_5_after,
        oracle_success_2p5_before,
        oracle_success_2p5_after,
        oracle_success_5_before,
        oracle_success_5_after,
        summary["before_stl_2p5"],
        summary["after_stl_2p5"],
        summary["before_stl_5"],
        summary["after_stl_5"],
        summary["before_avg_dtg"],
        summary["after_avg_dtg"],
        summary["before_avg_similarity"],
        summary["after_avg_similarity"],
        summary["before_progress_rate"],
        summary["after_progress_rate"],
        summary["before_avg_trajectory_length"],
        summary["after_avg_trajectory_length"],
        summary["before_avg_vlm_calls"],
        summary["after_avg_vlm_calls"],
        summary["before_avg_action_length"],
        summary["after_avg_action_length"],
    )

    if args.save_summary:
        save_summary_outputs(summary, args.output_dir)

if __name__ == "__main__":
    main()
