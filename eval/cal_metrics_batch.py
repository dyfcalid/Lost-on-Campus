import argparse
import csv
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from eval.cal_metrics import (
    SUMMARY_COLUMNS,
    _format_summary_value,
    _print_aligned_table,
    compute_summary_metrics,
    extract_trajectory_data,
    load_trajectory_data,
)


def _summary_header():
    return [label for _, label, _ in SUMMARY_COLUMNS]


def _parse_filter_values(values):
    if values is None:
        return None
    parsed = []
    for value in values:
        parsed.extend([item.strip() for item in value.split(",") if item.strip()])
    return parsed or None


def _summary_numeric_dict(summary, use_final=True):
    prefix = "after_" if use_final else "before_"
    return {
        metric_key: summary.get(f"{prefix}{metric_key}", np.nan)
        for metric_key, _, _ in SUMMARY_COLUMNS
    }


def _build_output_path(path, suffix):
    root, ext = os.path.splitext(path)
    if ext:
        return f"{root}_{suffix}{ext}"
    return f"{path}_{suffix}"


def discover_result_directories(outputs_root, scenes=None, models=None, keypoints=None, results_dir_names=None):
    scenes_set = set(scenes) if scenes else None
    models_set = set(models) if models else None
    keypoints_set = set(keypoints) if keypoints else None
    results_dir_names_set = set(results_dir_names) if results_dir_names else None

    discovered = []
    if not os.path.isdir(outputs_root):
        return discovered

    for scene in sorted(os.listdir(outputs_root)):
        scene_dir = os.path.join(outputs_root, scene)
        if not os.path.isdir(scene_dir):
            continue
        if scenes_set is not None and scene not in scenes_set:
            continue

        for result_dir_name in sorted(os.listdir(scene_dir)):
            result_dir = os.path.join(scene_dir, result_dir_name)
            if not os.path.isdir(result_dir) or not result_dir_name.startswith("results"):
                continue
            if results_dir_names_set is not None and result_dir_name not in results_dir_names_set:
                continue
            
            for model in sorted(os.listdir(result_dir)):
                model_dir = os.path.join(result_dir, model)
                if not os.path.isdir(model_dir):
                    continue
                if models_set is not None and model not in models_set:
                    continue
                
                for keypoint in sorted(os.listdir(model_dir)):
                    keypoint_dir = os.path.join(model_dir, keypoint)
                    if not os.path.isdir(keypoint_dir):
                        continue
                    if keypoints_set is not None and keypoint not in keypoints_set:
                        continue
                    
                    discovered.append(
                        {
                            "scene": scene,
                            "result_dir_name": result_dir_name,
                            "model": model,
                            "keypoint": keypoint,
                            "path": keypoint_dir,
                        }
                    )
    return discovered


def aggregate_numeric_summaries(summaries):
    if len(summaries) == 0:
        return {}
    aggregated = {}
    for metric_key, _, _ in SUMMARY_COLUMNS:
        values = np.asarray([summary.get(metric_key, np.nan) for summary in summaries], dtype=float)
        aggregated[metric_key] = float(np.nanmean(values)) if np.any(np.isfinite(values)) else np.nan
    aggregated["count"] = len(summaries)
    aggregated["num_trajectories"] = int(sum(summary.get("num_trajectories", 0) for summary in summaries))
    return aggregated


def aggregate_scene_model_rows(per_case_rows):
    grouped_rows = {}
    for row in per_case_rows:
        group_key = (row["scene"], row["model"])
        grouped_rows.setdefault(group_key, []).append(row)

    aggregated_rows = []
    for (scene, model), rows in sorted(grouped_rows.items()):
        aggregated = aggregate_numeric_summaries(rows)
        aggregated_rows.append(
            {
                "scene": scene,
                "model": model,
                "num_trajectories": aggregated["num_trajectories"],
                **{metric_key: aggregated.get(metric_key, np.nan) for metric_key, _, _ in SUMMARY_COLUMNS},
            }
        )
    return aggregated_rows


def build_average_rows(per_case_rows):
    average_rows = []
    model_names = sorted({row["model"] for row in per_case_rows})
    for model in model_names:
        model_rows = [row for row in per_case_rows if row["model"] == model]
        average_rows.append({"model": model, **aggregate_numeric_summaries(model_rows)})
    return average_rows


def _format_detail_rows(rows):
    return [
        [row["scene"], row["model"], row["num_trajectories"]] + [
            _format_summary_value(row.get(metric_key, np.nan), value_type)
            for metric_key, _, value_type in SUMMARY_COLUMNS
        ]
        for row in rows
    ]


def _format_average_rows(rows):
    return [
        [row["model"], row["count"]] + [
            _format_summary_value(row.get(metric_key, np.nan), value_type)
            for metric_key, _, value_type in SUMMARY_COLUMNS
        ]
        for row in rows
    ]


def print_batch_summary_tables(detail_rows, average_rows, title_suffix):
    detail_header = ["Scene", "Model", "Traj"] + _summary_header()
    avg_header = ["Model", "Scenes"] + _summary_header()

    print("\n" + "=" * 100)
    print(f"Batch Summary ({title_suffix})")
    print("=" * 100)
    _print_aligned_table(detail_header, _format_detail_rows(detail_rows))

    print("\n" + "=" * 100)
    print(f"Average by Model ({title_suffix})")
    print("=" * 100)
    _print_aligned_table(avg_header, _format_average_rows(average_rows))


def save_batch_summary_csv(rows, csv_path):
    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "model", "num_trajectories"] + _summary_header())
        for row in rows:
            writer.writerow(
                [row["scene"], row["model"], row["num_trajectories"]] + [
                    _format_summary_value(row.get(metric_key, np.nan), value_type)
                    for metric_key, _, value_type in SUMMARY_COLUMNS
                ]
            )
    print(f"Saved batch summary to {csv_path}")


def save_average_latex_table(average_rows, latex_path):
    latex_dir = os.path.dirname(latex_path)
    if latex_dir:
        os.makedirs(latex_dir, exist_ok=True)
    column_spec = "l" + "r" * (1 + len(SUMMARY_COLUMNS))
    lines = [
        "\\begin{tabular}{" + column_spec + "}",
        "\\toprule",
        "Model & Scenes & " + " & ".join(_summary_header()) + " \\\\",
        "\\midrule",
    ]

    for row in average_rows:
        formatted_metrics = [
            _format_summary_value(row.get(metric_key, np.nan), value_type)
            for metric_key, _, value_type in SUMMARY_COLUMNS
        ]
        lines.append(f"{row['model']} & {row['count']} & " + " & ".join(formatted_metrics) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}"])
    with open(latex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved average LaTeX table to {latex_path}")


def main():
    parser = argparse.ArgumentParser(description="Batch aggregate metrics from outputs/<scene>/results*/<model>/<keypoint>")
    parser.add_argument("--outputs_root", type=str, default="outputs")
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--scenes", nargs="*", default=None, help="Scene names to include. Supports comma-separated values.")
    parser.add_argument("--models", nargs="*", default=None, help="Model names to include. Supports comma-separated values.")
    parser.add_argument("--keypoints", nargs="*", default=None, help="Keypoint set names to include. Supports comma-separated values.")
    parser.add_argument("--results_dir_names", nargs="*", default=None, help="Result directory names to include, e.g. results results_old.")
    parser.add_argument("--batch_summary_csv", type=str, default=None, help="Base path to save batch summary CSVs. Will generate *_before_opt and *_after_opt files.")
    parser.add_argument("--average_latex_path", type=str, default=None, help="Base path to save average-result LaTeX tables. Will generate *_before_opt and *_after_opt files.")
    args = parser.parse_args()

    scenes = _parse_filter_values(args.scenes)
    models = _parse_filter_values(args.models)
    keypoints = _parse_filter_values(args.keypoints)
    results_dir_names = _parse_filter_values(args.results_dir_names)

    discovered = discover_result_directories(
        args.outputs_root,
        scenes=scenes,
        models=models,
        keypoints=keypoints,
        results_dir_names=results_dir_names,
    )
    if len(discovered) == 0:
        print("No matched result directories found.")
        return

    per_case_rows_before = []
    per_case_rows_after = []
    for item in discovered:
        traj_json_files = load_trajectory_data(item["path"])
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

        if len(all_final_distance_to_goal) == 0:
            continue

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

        base_row = {
            "scene": item["scene"],
            "result_dir_name": item["result_dir_name"],
            "model": item["model"],
            "keypoint": item["keypoint"],
            "num_trajectories": summary["num_trajectories"],
        }
        per_case_rows_before.append({**base_row, **_summary_numeric_dict(summary, use_final=False)})
        per_case_rows_after.append({**base_row, **_summary_numeric_dict(summary, use_final=True)})

    if len(per_case_rows_before) == 0:
        print("Matched directories exist, but no valid trajectories were found after filtering.")
        return

    detail_rows_before = aggregate_scene_model_rows(per_case_rows_before)
    detail_rows_after = aggregate_scene_model_rows(per_case_rows_after)
    average_rows_before = build_average_rows(detail_rows_before)
    average_rows_after = build_average_rows(detail_rows_after)

    print_batch_summary_tables(detail_rows_before, average_rows_before, "Before Pose Opt")
    print_batch_summary_tables(detail_rows_after, average_rows_after, "After Pose Opt")

    batch_summary_csv = args.batch_summary_csv or os.path.join(args.output_dir, "batch_summary.csv")
    average_latex_path = args.average_latex_path or os.path.join(args.output_dir, "batch_average.tex")

    save_batch_summary_csv(detail_rows_before, _build_output_path(batch_summary_csv, "before_opt"))
    save_batch_summary_csv(detail_rows_after, _build_output_path(batch_summary_csv, "after_opt"))
    save_average_latex_table(average_rows_before, _build_output_path(average_latex_path, "before_opt"))
    save_average_latex_table(average_rows_after, _build_output_path(average_latex_path, "after_opt"))


if __name__ == "__main__":
    main()
