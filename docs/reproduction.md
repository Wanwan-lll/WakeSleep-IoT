# Reproducing the protocols

Run commands from the repository root. The planner prints the experiment matrix. Counts in a plan describe scheduled work. Only finished trajectories with valid records should enter a result table.

## 1. Choose an environment

| Purpose | Installation |
| --- | --- |
| Inspect either plan, run a synthetic CPU trajectory or test the domain split | `python -m pip install "PyYAML>=6,<7"` |
| Build the datasets and analyze runs | `python -m pip install -r requirements.txt` |
| Run the model tests and edge workers | `python -m pip install -r requirements-model.txt` with the appropriate PyTorch build for the machine |
| Start the teacher automatically | Install a compatible `vllm` executable on the GPU host. An existing compatible chat endpoint can also be supplied via `--url`. |

The full launcher uses four distinct CUDA indices. By default, index 0 serves the teacher and indices 1–3 run workers. The original experiments used A800 GPUs. Use Linux for the GPU launcher. Local planning, synthetic CPU replay and the test suite also run on Windows. Model tests use a randomly initialized tiny Qwen3 and a local scripted HTTP server.

```bash
python -m unittest discover -s tests -p "test_a_full.py"
python -m unittest discover -s tests -p "test_v17.py"
# The full suite requires the model dependencies.
python -m unittest discover -s tests -v
```

The unit tests use a deterministic in-memory workload if the real trace is absent. Experiment runs requesting Alibaba data always require the generated trace file.

## 2. Supply local model directories

Set `WAKESLEEP_MODELS` to a directory with these subdirectories, each containing its own model configuration, tokenizer and weights.

```text
models/
  Qwen3-4B/
  Qwen3-8B/
  gemma-4-31B-it/
```

Use the exact model checkpoints available to you under their respective terms. The [model configuration](../configs/experiment.yaml) lists lookup names. The resolver also accepts absolute local paths in that file. Keep local changes private. The teacher server listens on loopback by default and uses the alias `cloud-teacher-31b`. Only use a trusted teacher endpoint because sampled observations are sent to it.

`PROJECT_ROOT` controls the dataset, model and teacher-cache root. It defaults to `local_run_data/wakesleep`. Run summaries live under `local_run_data/v17` in the checkout. Use a separate working copy for a different experiment revision to avoid mixing cached results.

## 3. Protocol A

The protocol uses seed 2026. Each domain contributes six Wake and nine evaluation cases per wave. Evaluation prompts are unique and disjoint from Wake prompts **within the same domain and wave**. The final rewiring test uses 40 additional cases per domain. The schema selected by `load_a_config()` is `iotj_v1.7a_disjoint`.

### Prepare frozen inputs

Obtain the upstream inputs separately and place them under `data_raw/a/` with the filenames below. The [offline preparation script](../scripts/prepare_a.py) checks the SHA-256 of each file before building the benchmark. A changing upstream export can have a different hash. Use the corresponding original revision when checking exact inputs.

| Upstream dataset | Split | Local filename |
| --- | --- | --- |
| [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | test | `test.parquet` |
| [prnshv/ORANBench](https://huggingface.co/datasets/prnshv/ORANBench) | train | `oran.parquet` |
| [google/IFEval](https://huggingface.co/datasets/google/IFEval) | train | `ifeval.jsonl` |

```bash
python -m scripts.prepare_a data_raw/a
python -m v17.launch --experiment a --mode full --plan
```

The first command also verifies initial violations, guardrail separation and the existence of feasible joint actions. For exploratory runs, `python -m scripts.01_prepare_datasets --mode full --v17-a` uses available dataset loaders and may fetch upstream data. Use a separate `PROJECT_ROOT` for this route. A match with the frozen upstream inputs is not guaranteed.

### Run and export

The first command below launches model jobs. The second validates all 26 completed method reports before writing `results/a/methods.csv` and `results/a/waves.csv`.

```bash
python -m v17.launch --experiment a --mode full --devices 0,1,2,3
python -m scripts.report_a
```

The raw summary folder is `local_run_data/v17/full/a/iotj_v1.7a_disjoint/legacy/`. Each JSON contains a method summary and 20 wave records. The exporter checks consistency across domain counts, hop counts and overall totals. Rates can reflect action projection. Inspect the projection metric separately before interpreting raw model behavior. Wave reports cannot reconstruct per-example model responses or a trained checkpoint.

## 4. Protocol B

Obtain `MSRTQps_0.tar.gz` and `MSRTQps_1.tar.gz` from [Alibaba Cluster Trace Microservices v2021](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2021) under the upstream access terms. Keep them in `data_raw/`. The [builder](../v17/trace.py) checks both input hashes. It selects eight services using the initial 20-minute calibration window and replays the following 40 minutes. The generated `configs/mec_trace.json` stays local.

```bash
python -m v17.trace --input data_raw
python -m v17.suite cpu --mode pilot
python -m scripts.report_v17 cpu --mode pilot
python -m v17.launch --experiment b --mode pilot --plan
```

The pilot samples waves 1, 8, 9, 13, 17 and 20 with six steps per wave. The paper configuration covers 20 waves with 12 steps per wave. Use the environment flag below to restrict the GPU matrix to Alibaba replay and run the calibration procedure. It plans 180 CPU and 90 GPU trajectories. Without the flag, the generic full grid also includes synthetic GPU trajectories.

```bash
WAKESLEEP_PAPER_B=1 python -m v17.launch --experiment b --mode full --plan
# This command starts the four-GPU run.
WAKESLEEP_PAPER_B=1 python -m v17.launch --experiment b --mode full --devices 0,1,2,3
python -m scripts.paper_b
```

The GPU workers use 20 MMLU-Pro retention prompts. The pinned A inputs supply them locally. Without a local cache the B loader may contact the upstream dataset provider. Calibration uses separate synthetic seeds. Its selected settings are frozen before evaluation.

The simulated link models delay, capacity and interruptions. One logical step represents ten seconds. Wall-clock inference, virtual communication and simulated SLA duration have distinct meanings. Use the run fingerprint printed by the planner to find `steps.jsonl`, `summary.json` and the compact `paper_b.json`. The fingerprint depends on both configuration and source code, including portability edits. When restarted, the scheduler skips completed jobs and reruns an incomplete trajectory from its initial state.

### Optional Kubernetes testbed

Live runs require an explicit `--context` and a dedicated disposable test cluster with `kubectl`. Review [the manifests](../v17/kube.py) before using the option. Each live job creates and removes its own namespace and changes replica counts. The HTTP workload measures service response and estimates utilization. Treat simulated and live results separately. A successful simulation or manifest test does not establish live deployment performance.
