import os
import re
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


class ExperimentAnalysisAgent:
    """
    A research-oriented experiment analysis agent for MARL / RL / FL experiments.

    Supported input:
    1. JSON logs with structure like:
       {
           "Smax": {
               "3s_vs_5z": {
                   "ff_mappo": {
                       "seed_0": {
                           "absolute_metrics": {...},
                           "step_0": {
                               "step_count": 163840,
                               "mean_episode_return": [0.3],
                               "win_rate": [0.1]
                           }
                       }
                   }
               }
           }
       }

    2. CSV logs with columns such as:
       step_count, mean_episode_return, win_rate, actor_grad_norm, critic_grad_norm, ...
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str = "analysis_output",
        metrics: Optional[List[str]] = None,
        final_ratio: float = 0.1,
        baseline: Optional[str] = None,
        target_metric: str = "mean_episode_return",
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.metrics = metrics or [
            "mean_episode_return",
            "win_rate",
            "actor_grad_norm",
            "critic_grad_norm",
            "actor_grad_norm_var",
            "critic_grad_norm_var",
            "actor_update_norm",
            "critic_update_norm",
        ]
        self.final_ratio = final_ratio
        self.baseline = baseline
        self.target_metric = target_metric

        self.raw_records: List[Dict[str, Any]] = []
        self.curve_df: Optional[pd.DataFrame] = None
        self.summary_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "plots").mkdir(parents=True, exist_ok=True)

    def run(self):
        print("[Agent] Loading experiment logs...")
        self.load_all_files()

        if len(self.raw_records) == 0:
            raise RuntimeError("No valid experiment records were found.")

        print(f"[Agent] Loaded {len(self.raw_records)} records.")

        self.curve_df = pd.DataFrame(self.raw_records)
        self.curve_df = self.curve_df.sort_values(
            by=["environment", "task", "algorithm", "seed", "step_count"]
        )

        print("[Agent] Computing final performance summary...")
        self.summary_df = self.compute_summary()

        print("[Agent] Running significance tests...")
        self.test_df = self.run_significance_tests()

        print("[Agent] Saving tables...")
        self.save_tables()

        print("[Agent] Plotting learning curves...")
        self.plot_all_curves()

        print("[Agent] Generating paper-style report...")
        self.generate_report()

        print(f"[Agent] Analysis finished. Results saved to: {self.output_dir}")

    def load_all_files(self):
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {self.input_dir}")

        files = list(self.input_dir.rglob("*"))
        json_files = [f for f in files if f.suffix.lower() == ".json"]
        csv_files = [f for f in files if f.suffix.lower() == ".csv"]

        for file_path in json_files:
            try:
                self.load_json_file(file_path)
            except Exception as e:
                print(f"[Warning] Failed to load JSON file {file_path}: {e}")

        for file_path in csv_files:
            try:
                self.load_csv_file(file_path)
            except Exception as e:
                print(f"[Warning] Failed to load CSV file {file_path}: {e}")

    def load_json_file(self, file_path: Path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        parsed = self.parse_json_log(data, file_path)
        self.raw_records.extend(parsed)

    def parse_json_log(self, data: Dict[str, Any], file_path: Path) -> List[Dict[str, Any]]:
        records = []
        for env_name, env_data in data.items():
            if not isinstance(env_data, dict):
                continue
            for task_name, task_data in env_data.items():
                if not isinstance(task_data, dict):
                    continue
                for alg_name, alg_data in task_data.items():
                    if not isinstance(alg_data, dict):
                        continue
                    for seed_name, seed_data in alg_data.items():
                        if not isinstance(seed_data, dict):
                            continue
                        seed = self.extract_seed(seed_name)
                        step_items = []
                        for key, value in seed_data.items():
                            if key.startswith("step_") and isinstance(value, dict):
                                step_items.append((key, value))
                        step_items = sorted(
                            step_items,
                            key=lambda x: self.safe_int(x[0].replace("step_", ""))
                        )

                        for step_key, step_data in step_items:
                            if "step_count" not in step_data:
                                continue
                            record = {
                                "source_file": str(file_path),
                                "environment": env_name,
                                "task": task_name,
                                "algorithm": alg_name,
                                "seed": seed,
                                "step_key": step_key,
                                "step_count": step_data.get("step_count"),
                            }
                            for metric in self.metrics:
                                if metric in step_data:
                                    record[metric] = self.extract_metric_value(step_data[metric])
                            records.append(record)
        return records

    def load_csv_file(self, file_path: Path):
        df = pd.read_csv(file_path)
        env, task, alg, seed = self.infer_metadata_from_filename(file_path.name)

        if "step_count" not in df.columns:
            possible_step_cols = ["step", "timestep", "timesteps", "global_step", "Step"]
            found = None
            for col in possible_step_cols:
                if col in df.columns:
                    found = col
                    break
            if found is not None:
                df = df.rename(columns={found: "step_count"})
            else:
                df["step_count"] = np.arange(len(df))

        for _, row in df.iterrows():
            record = {
                "source_file": str(file_path),
                "environment": env,
                "task": task,
                "algorithm": alg,
                "seed": seed,
                "step_key": None,
                "step_count": row["step_count"],
            }
            for metric in self.metrics:
                if metric in df.columns:
                    record[metric] = row[metric]
            self.raw_records.append(record)

    @staticmethod
    def extract_metric_value(value: Any) -> Optional[float]:
        if isinstance(value, list):
            if len(value) == 0:
                return None
            return float(value[0])
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        return None

    @staticmethod
    def extract_seed(seed_name: str) -> int:
        match = re.search(r"seed[_-]?(\d+)", str(seed_name), re.IGNORECASE)
        if match:
            return int(match.group(1))
        match = re.search(r"(\d+)", str(seed_name))
        if match:
            return int(match.group(1))
        return -1

    @staticmethod
    def safe_int(x: str) -> int:
        try:
            return int(x)
        except Exception:
            return 0

    def infer_metadata_from_filename(self, filename: str) -> Tuple[str, str, str, int]:
        clean_name = filename.replace("(1)", "")
        name = Path(clean_name).stem
        lower = name.lower()

        seed = -1
        seed_match = re.search(r"seed[_-]?(\d+)", name, re.IGNORECASE)
        if seed_match:
            seed = int(seed_match.group(1))

        if "smax" in lower:
            env = "Smax"
        elif "rware" in lower:
            env = "RWARE"
        elif "mabrax" in lower:
            env = "MaBrax"
        elif "mujoco" in lower:
            env = "MAMujoco"
        else:
            env = "UnknownEnv"

        task = "UnknownTask"
        known_tasks = [
            "3s_vs_5z", "3s5z_vs_3s6z", "10m_vs_11m",
            "tiny-2ag", "tiny-2ag-hard", "medium-4ag", "medium-4ag-hard",
            "halfcheetah_6x1", "2halfcheetah",
        ]
        for t in known_tasks:
            if t.lower() in lower:
                task = t
                break

        alg = "UnknownAlg"
        known_algs = [
            "adancg", "ff_mappo-fixedbeta", "fixedbeta",
            "ff_mappo", "mappo", "ff_ippo", "ippo",
            "ff_sable", "sable", "mat",
        ]
        for a in known_algs:
            if a.lower() in lower:
                alg = a
                break
        return env, task, alg, seed

    def compute_summary(self) -> pd.DataFrame:
        df = self.curve_df.copy()
        summary_records = []
        group_cols = ["environment", "task", "algorithm", "seed"]

        for group_key, group_df in df.groupby(group_cols):
            env, task, alg, seed = group_key
            group_df = group_df.sort_values("step_count")
            n = len(group_df)
            if n == 0:
                continue
            final_n = max(1, int(np.ceil(n * self.final_ratio)))
            final_df = group_df.tail(final_n)

            record = {
                "environment": env,
                "task": task,
                "algorithm": alg,
                "seed": seed,
                "num_steps": n,
                "final_ratio": self.final_ratio,
                "final_step_start": final_df["step_count"].min(),
                "final_step_end": final_df["step_count"].max(),
            }

            for metric in self.metrics:
                if metric in final_df.columns:
                    values = pd.to_numeric(final_df[metric], errors="coerce").dropna()
                    if len(values) > 0:
                        record[f"{metric}_final_mean"] = values.mean()
                        record[f"{metric}_final_std"] = values.std(ddof=1) if len(values) > 1 else 0.0
                        record[f"{metric}_final_last"] = values.iloc[-1]
            summary_records.append(record)

        seed_summary = pd.DataFrame(summary_records)
        if seed_summary.empty:
            return seed_summary

        alg_summary_records = []
        group_cols = ["environment", "task", "algorithm"]

        for group_key, group_df in seed_summary.groupby(group_cols):
            env, task, alg = group_key
            record = {
                "environment": env,
                "task": task,
                "algorithm": alg,
                "num_seeds": group_df["seed"].nunique(),
            }

            for metric in self.metrics:
                col = f"{metric}_final_mean"
                if col in group_df.columns:
                    values = pd.to_numeric(group_df[col], errors="coerce").dropna()
                    if len(values) > 0:
                        record[f"{metric}_mean_across_seeds"] = values.mean()
                        record[f"{metric}_std_across_seeds"] = values.std(ddof=1) if len(values) > 1 else 0.0
                        record[f"{metric}_sem_across_seeds"] = (
                            values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
                        )
            alg_summary_records.append(record)

        return pd.DataFrame(alg_summary_records)

    def run_significance_tests(self) -> pd.DataFrame:
        df = self.curve_df.copy()
        metric = self.target_metric
        if metric not in df.columns:
            print(f"[Warning] Target metric {metric} not found. Skip significance tests.")
            return pd.DataFrame()

        final_seed_values = []
        group_cols = ["environment", "task", "algorithm", "seed"]

        for group_key, group_df in df.groupby(group_cols):
            env, task, alg, seed = group_key
            group_df = group_df.sort_values("step_count")
            final_n = max(1, int(np.ceil(len(group_df) * self.final_ratio)))
            final_df = group_df.tail(final_n)
            values = pd.to_numeric(final_df[metric], errors="coerce").dropna()
            if len(values) == 0:
                continue
            final_seed_values.append({
                "environment": env,
                "task": task,
                "algorithm": alg,
                "seed": seed,
                metric: values.mean(),
            })

        value_df = pd.DataFrame(final_seed_values)
        if value_df.empty:
            return pd.DataFrame()

        test_records = []
        for (env, task), sub_df in value_df.groupby(["environment", "task"]):
            algorithms = sorted(sub_df["algorithm"].unique())
            if self.baseline is not None and self.baseline in algorithms:
                pairs = [(alg, self.baseline) for alg in algorithms if alg != self.baseline]
            else:
                pairs = []
                for i in range(len(algorithms)):
                    for j in range(i + 1, len(algorithms)):
                        pairs.append((algorithms[i], algorithms[j]))

            for alg_a, alg_b in pairs:
                values_a = sub_df[sub_df["algorithm"] == alg_a][metric].dropna().values
                values_b = sub_df[sub_df["algorithm"] == alg_b][metric].dropna().values
                if len(values_a) < 2 or len(values_b) < 2:
                    continue

                _, t_p = stats.ttest_ind(values_a, values_b, equal_var=False)
                try:
                    _, u_p = stats.mannwhitneyu(values_a, values_b, alternative="two-sided")
                except Exception:
                    u_p = np.nan
                effect = self.cohens_d(values_a, values_b)

                test_records.append({
                    "environment": env,
                    "task": task,
                    "metric": metric,
                    "algorithm_a": alg_a,
                    "algorithm_b": alg_b,
                    "mean_a": np.mean(values_a),
                    "std_a": np.std(values_a, ddof=1),
                    "mean_b": np.mean(values_b),
                    "std_b": np.std(values_b, ddof=1),
                    "t_test_p": t_p,
                    "mannwhitney_p": u_p,
                    "cohens_d": effect,
                    "significant_0.05_ttest": t_p < 0.05,
                    "significant_0.05_mannwhitney": u_p < 0.05,
                })

        return pd.DataFrame(test_records)

    @staticmethod
    def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
        n1, n2 = len(a), len(b)
        if n1 < 2 or n2 < 2:
            return np.nan
        s1 = np.var(a, ddof=1)
        s2 = np.var(b, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
        if pooled_std == 0:
            return 0.0
        return (np.mean(a) - np.mean(b)) / pooled_std

    def save_tables(self):
        if self.curve_df is not None:
            self.curve_df.to_csv(self.output_dir / "all_curve_records.csv", index=False)
        if self.summary_df is not None:
            self.summary_df.to_csv(self.output_dir / "summary_metrics.csv", index=False)
        if self.test_df is not None and not self.test_df.empty:
            self.test_df.to_csv(self.output_dir / "significance_tests.csv", index=False)

    def plot_all_curves(self):
        df = self.curve_df.copy()
        for metric in self.metrics:
            if metric not in df.columns:
                continue
            metric_df = df.dropna(subset=[metric])
            if metric_df.empty:
                continue
            for (env, task), sub_df in metric_df.groupby(["environment", "task"]):
                self.plot_metric_curve(sub_df, env, task, metric)

    def plot_metric_curve(self, df: pd.DataFrame, env: str, task: str, metric: str):
        plt.figure(figsize=(7.5, 5.2))
        for alg, alg_df in df.groupby("algorithm"):
            curve = self.aggregate_curve_by_step(alg_df, metric)
            if curve.empty:
                continue
            x = curve["step_count"].values
            y = curve["mean"].values
            std = curve["std"].values
            plt.plot(x, y, label=alg, linewidth=2)
            plt.fill_between(x, y - std, y + std, alpha=0.18)

        plt.xlabel("Timesteps")
        plt.ylabel(metric.replace("_", " "))
        plt.title(f"{env} / {task} / {metric}")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        save_path = self.output_dir / "plots" / f"{self.safe_filename(env)}_{self.safe_filename(task)}_{self.safe_filename(metric)}.png"
        plt.savefig(save_path, dpi=300)
        plt.close()

    @staticmethod
    def aggregate_curve_by_step(df: pd.DataFrame, metric: str) -> pd.DataFrame:
        tmp = df[["step_count", "seed", metric]].copy()
        tmp[metric] = pd.to_numeric(tmp[metric], errors="coerce")
        tmp = tmp.dropna(subset=[metric])
        if tmp.empty:
            return pd.DataFrame()
        grouped = tmp.groupby("step_count")[metric].agg(["mean", "std", "count"]).reset_index()
        grouped["std"] = grouped["std"].fillna(0.0)
        return grouped

    @staticmethod
    def safe_filename(name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(name))

    def generate_report(self):
        report_path = self.output_dir / "analysis_report.md"
        lines = []
        lines.append("# Experiment Analysis Report\n")
        lines.append("This report is automatically generated by the Experiment Analysis Agent.\n\n")
        lines.append("## 1. Analysis Setting\n")
        lines.append(f"- Final performance window: last {self.final_ratio * 100:.1f}% timesteps\n")
        lines.append(f"- Target metric for significance test: `{self.target_metric}`\n")
        if self.baseline:
            lines.append(f"- Baseline algorithm: `{self.baseline}`\n")
        else:
            lines.append("- Baseline algorithm: not specified; all pairwise comparisons are performed.\n")
        lines.append("\n")
        lines.append("## 2. Summary of Final Performance\n\n")

        if self.summary_df is None or self.summary_df.empty:
            lines.append("No summary results were generated.\n")
        else:
            display_cols = [
                "environment", "task", "algorithm", "num_seeds",
                f"{self.target_metric}_mean_across_seeds",
                f"{self.target_metric}_std_across_seeds",
            ]
            display_cols = [c for c in display_cols if c in self.summary_df.columns]
            lines.append(self.summary_df[display_cols].to_markdown(index=False))
            lines.append("\n\n")

        lines.append("## 3. Statistical Significance Tests\n\n")
        if self.test_df is None or self.test_df.empty:
            lines.append("No valid significance test was performed. This may be due to insufficient seeds.\n\n")
        else:
            display_cols = [
                "environment", "task", "algorithm_a", "algorithm_b",
                "mean_a", "mean_b", "t_test_p", "mannwhitney_p",
                "cohens_d", "significant_0.05_ttest",
            ]
            display_cols = [c for c in display_cols if c in self.test_df.columns]
            lines.append(self.test_df[display_cols].to_markdown(index=False))
            lines.append("\n\n")

        lines.append("## 4. Paper-style Result Interpretation\n\n")
        lines.extend(self.generate_paper_style_interpretation())
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("".join(lines))

    def generate_paper_style_interpretation(self) -> List[str]:
        lines = []
        if self.summary_df is None or self.summary_df.empty:
            return ["No valid summary is available for interpretation.\n"]
        metric_mean_col = f"{self.target_metric}_mean_across_seeds"
        metric_std_col = f"{self.target_metric}_std_across_seeds"
        if metric_mean_col not in self.summary_df.columns:
            return [f"The target metric `{self.target_metric}` is unavailable in the summary table.\n"]

        for (env, task), sub_df in self.summary_df.groupby(["environment", "task"]):
            sub_df = sub_df.dropna(subset=[metric_mean_col])
            if sub_df.empty:
                continue
            ascending = self.is_lower_better(self.target_metric)
            ranked = sub_df.sort_values(metric_mean_col, ascending=ascending)
            best = ranked.iloc[0]
            best_alg = best["algorithm"]
            best_mean = best[metric_mean_col]
            best_std = best[metric_std_col] if metric_std_col in best else np.nan
            lines.append(f"### {env} / {task}\n\n")

            if ascending:
                lines.append(f"On `{task}`, `{best_alg}` achieves the best final `{self.target_metric}` with {best_mean:.4f} ± {best_std:.4f}. ")
            else:
                lines.append(f"On `{task}`, `{best_alg}` achieves the highest final `{self.target_metric}` with {best_mean:.4f} ± {best_std:.4f}. ")

            if len(ranked) >= 2:
                second = ranked.iloc[1]
                second_alg = second["algorithm"]
                second_mean = second[metric_mean_col]
                if ascending:
                    improvement = (second_mean - best_mean) / (abs(second_mean) + 1e-8) * 100
                    lines.append(f"Compared with the second-best method `{second_alg}`, `{best_alg}` reduces `{self.target_metric}` by approximately {improvement:.2f}%. ")
                else:
                    improvement = (best_mean - second_mean) / (abs(second_mean) + 1e-8) * 100
                    lines.append(f"Compared with the second-best method `{second_alg}`, `{best_alg}` improves `{self.target_metric}` by approximately {improvement:.2f}%. ")

            if self.test_df is not None and not self.test_df.empty:
                related_tests = self.test_df[
                    (self.test_df["environment"] == env)
                    & (self.test_df["task"] == task)
                    & ((self.test_df["algorithm_a"] == best_alg) | (self.test_df["algorithm_b"] == best_alg))
                ]
                significant_tests = related_tests[related_tests["significant_0.05_ttest"] == True]
                if not significant_tests.empty:
                    lines.append("The significance test further indicates that the performance difference between the best-performing method and at least one competing baseline is statistically significant under Welch's t-test. ")
                else:
                    lines.append("The statistical test does not show a consistently significant difference at the 0.05 level, suggesting that the observed performance gap should be interpreted together with convergence speed and stability. ")

            lines.append("These results can be used to support the discussion on convergence efficiency, training stability, and robustness across random seeds.\n\n")
        return lines

    @staticmethod
    def is_lower_better(metric: str) -> bool:
        lower_better_keywords = ["loss", "fid", "distance", "error", "variance", "var", "grad_norm_var"]
        metric_lower = metric.lower()
        return any(k in metric_lower for k in lower_better_keywords)


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment Analysis Agent for MARL/RL research logs.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing JSON/CSV experiment logs.")
    parser.add_argument("--output_dir", type=str, default="analysis_output", help="Directory to save analysis results.")
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=[
            "mean_episode_return", "win_rate",
            "actor_grad_norm", "critic_grad_norm",
            "actor_grad_norm_var", "critic_grad_norm_var",
            "actor_update_norm", "critic_update_norm",
        ],
        help="Metrics to extract and analyze.",
    )
    parser.add_argument("--final_ratio", type=float, default=0.1, help="Final ratio of timesteps used for final performance statistics.")
    parser.add_argument("--baseline", type=str, default=None, help="Baseline algorithm for significance testing.")
    parser.add_argument("--target_metric", type=str, default="mean_episode_return", help="Main metric for ranking and significance tests.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    agent = ExperimentAnalysisAgent(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        metrics=args.metrics,
        final_ratio=args.final_ratio,
        baseline=args.baseline,
        target_metric=args.target_metric,
    )
    agent.run()
