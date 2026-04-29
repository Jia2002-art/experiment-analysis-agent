# Experiment Analysis Agent

A lightweight research-oriented analysis tool for reinforcement learning / multi-agent reinforcement learning experiment logs.

It automatically reads JSON / CSV logs, extracts metrics across environments, tasks, algorithms and random seeds, computes final-window statistics, performs significance tests, plots learning curves, and generates a paper-style Markdown report.

## Features

- Read nested JSON experiment logs
- Read CSV experiment logs
- Support multiple environments, tasks, algorithms and seeds
- Extract common MARL metrics:
  - `mean_episode_return`
  - `win_rate`
  - `actor_grad_norm`
  - `critic_grad_norm`
  - `actor_grad_norm_var`
  - `critic_grad_norm_var`
  - `actor_update_norm`
  - `critic_update_norm`
- Compute final performance over the last 10% timesteps by default
- Compute mean, standard deviation and standard error across seeds
- Run Welch's t-test and Mann-Whitney U test
- Generate learning curves with mean and standard deviation bands
- Generate a paper-style analysis report

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

Run on the example data:

```bash
python experiment_analysis_agent.py \
  --input_dir examples \
  --output_dir analysis_output \
  --target_metric mean_episode_return \
  --baseline ff_mappo-fixedbeta
```

After running, the output folder will contain:

```text
analysis_output/
├── all_curve_records.csv
├── summary_metrics.csv
├── significance_tests.csv
├── analysis_report.md
└── plots/
```

## Basic Usage

Analyze your own experiment folder:

```bash
python experiment_analysis_agent.py \
  --input_dir result \
  --output_dir analysis_output \
  --target_metric mean_episode_return
```

Use a baseline algorithm for significance testing:

```bash
python experiment_analysis_agent.py \
  --input_dir result \
  --output_dir analysis_output \
  --target_metric win_rate \
  --baseline ff_mappo-fixedbeta
```

Analyze gradient variance:

```bash
python experiment_analysis_agent.py \
  --input_dir result \
  --output_dir analysis_output_grad \
  --target_metric critic_grad_norm_var \
  --baseline ff_mappo-fixedbeta
```

## Supported JSON Format

The recommended JSON structure is:

```json
{
  "Smax": {
    "3s_vs_5z": {
      "adancg": {
        "seed_0": {
          "step_0": {
            "step_count": 100000,
            "mean_episode_return": [0.5],
            "win_rate": [0.1]
          }
        }
      }
    }
  }
}
```

## Supported CSV Format

A CSV file should contain at least one timestep column and one metric column.

Recommended columns:

```text
step_count,mean_episode_return,win_rate,actor_grad_norm,critic_grad_norm
```

If `step_count` is missing, the script will use the row index as the timestep.

Metadata such as environment, task, algorithm and seed are inferred from the filename when using CSV files.

Example filename:

```text
ff_mappo-rware-tiny-2ag-seed0.csv
```

## Command Line Arguments

| Argument | Description | Default |
|---|---|---|
| `--input_dir` | Folder containing JSON/CSV experiment logs | Required |
| `--output_dir` | Folder to save outputs | `analysis_output` |
| `--target_metric` | Main metric for ranking and significance tests | `mean_episode_return` |
| `--baseline` | Baseline algorithm for statistical comparison | None |
| `--final_ratio` | Final timestep ratio used for final performance | `0.1` |
| `--metrics` | Metrics to extract and analyze | Common MARL metrics |

## Notes

- For metrics such as `mean_episode_return` and `win_rate`, higher is treated as better.
- For metrics containing keywords such as `loss`, `fid`, `error`, `variance`, or `var`, lower is treated as better.
- Statistical tests require at least two seeds for each compared algorithm.

## Project Structure

```text
experiment-analysis-agent/
├── experiment_analysis_agent.py
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
└── examples/
    └── sample_marl_log.json
```

## License

MIT License.
