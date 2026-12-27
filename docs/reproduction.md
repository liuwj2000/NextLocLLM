# NextLocLLM experiments and reproduction

This guide follows two experiments supported by the city loaders in the repository. In supervised prediction, both the model and the candidate index use Xi'an data. In zero-shot transfer, the model retains the weights learned in Xi'an and the candidate index changes to Chengdu.

## What you need

| Stage | Included | Required separately |
| --- | --- | --- |
| Check candidate ranking | [CPU example](../README.md#try-location-retrieval-on-cpu) and city configuration | Python 3 |
| Check input paths | [File inventory and check](data_processing.md#check-the-local-files) | Python 3. The check reports missing files even on a fresh clone. |
| Train in Xi'an | Loader, model, pipeline and [launch example](../traj_run.sh) | Prepared city files, model weights, compatible environment and the configuration and checkpoint steps below |
| Evaluate in Chengdu | Chengdu loader, grid path and test routine | Prepared Chengdu files and a compatible saved Xi'an model |

The original training environment, full raw-to-sample conversion, processed city files and trained checkpoints are not included. The commands below identify the entry points and arguments. A fresh clone can run the CPU examples. Training and cross-city evaluation require the additional preparation described here.

## Environment and working directory

Start in the repository root, where `run_model_NextlocLLM_MER.py` and `user_config/` are located. Use a separate environment for the GPU workflow.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. The launch script uses Bash. Select a CUDA-enabled PyTorch build compatible with your hardware. The scripts import the following packages.

| Component | Python packages and assets |
| --- | --- |
| Backbone and training | `torch`, `transformers`, `accelerate`, `peft`, `tqdm` and [GPT-2](https://huggingface.co/openai-community/gpt2) |
| Arrays, grids and metrics | `numpy`, `pandas`, `scipy`, `matplotlib` |
| LibCity pipeline imports | `ray` with Tune support, including the `ray.tune.suggest` import paths used in the source |

The repository has no version lock. Check that the environment supports the exact imports in [the training pipeline](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L1-L33). In particular, importing the entry point can fail on a Ray installation without `ray.tune.suggest`, even when no tuning job is requested.

After installing compatible packages, check the environment before launching training.

```sh
python -c "import torch, transformers, peft, accelerate, ray; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
python run_model_NextlocLLM_MER.py --help
```

The second command imports the pipeline before it parses `--help`. The launcher requests eight GPUs and BF16. Check device availability and precision support for your installation. The training loop calls `model.module.calculate_loss`, which assumes a wrapped model. Reducing the process count to one may require adapting that call.

## Before a full run

The following points affect whether a run starts and which weights are evaluated.

1. **Resolve the legacy dataset configuration.** The [training entry](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L221-L229) and [test entry](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L451-L459) pass `METR_LA` as a dataset identifier to LibCity. The [parser](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/config/config_parser.py#L102-L129) consequently opens `./raw_data/METR_LA/config.json`. This file is absent. Restore the matching configuration from the original environment or resolve that dependency in a local implementation before launching. The actual trajectory loaders are selected by the city JSON files.
2. **Prepare the city inputs.** Run the [file check](data_processing.md#check-the-local-files). Both loaders construct train, validation and test datasets, even in evaluation mode. A city with only test files will fail in the current loader. The test protocol uses only the held-out target split for scoring.
3. **Align checkpoint selection and loading.** The [training block](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L401-L421) writes a PyTorch state dictionary to `./NextlocLLM/save_file/NextlocLLM.pth`. Its current comparison selects a **lower** validation Hit@10. For selection by this metric, keep the highest validation Hit@10. The [test routine](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L537-L556) calls `accelerator.load_state` on `--save_dir` and expects an Accelerate state directory. A standalone `.pth` file cannot be passed directly as that directory. Use a matching save/load pair and confirm the checkpoint identity before reporting scores.
4. **Preserve the run settings.** Save the exact input version, grid order, feature switches, base model revision, package versions, seed, device count and selected epoch. The last training epoch and the selected checkpoint can differ.

## Supervised prediction in Xi'an

The [Xi'an configuration](../user_config/xian.json) selects `XianNextlocLLMDatasetMer`. Use `--config_file user_config/xian` without the extension. The parser appends `.json`. Command-line values take precedence over city settings and defaults.

| Parameter | Value in the launch example | Interpretation |
| --- | --- | --- |
| `--llm_model`, `--num_layer` | `gpt2`, 6 | Retain the first six GPT-2 blocks |
| `--learning_rate` | 0.0002 | Adam learning rate |
| `--batch_size` | 128 | DataLoader batch size before distributed preparation |
| `--max_epoch` | 100 | Explicit shell setting. The [model JSON](../libcity/config/model/traj_loc_pred/NextlocLLM_MER_lora.json) instead defaults to 30. |
| `--if_prompt`, `--if_llm_poi` | 1, 1 | Include the task prompt and description-based POI features |
| `--if_sim`, `--if_lora` | 0, 0 | Coordinate regression and partial backbone tuning |
| `--if_dur_emb`, `--if_dur_loss` | 1, 0 | Include duration as an input without adding a duration loss |
| `--seed` | 0 | Entry-point default |

The [optimizer and accelerator setup](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L296-L317) uses gradient accumulation over eight steps and Adam weight decay of 0.01. The published shell example redirects output to `Xian_7.log`. Preserve any previous file with that name before running it.

After satisfying the prerequisites, the repository's training launch is

```sh
bash traj_run.sh
```

To use a 30-epoch budget instead, the equivalent argument list below explicitly selects 30 epochs and seed 0. It is a separate experiment setting. The example assumes eight BF16-capable GPUs and the same setup requirements as the shell script.

```sh
accelerate launch --gpu_ids all --mixed_precision bf16 --num_processes 8 \
  run_model_NextlocLLM_MER.py --config_file user_config/xian \
  --llm_model gpt2 --num_layer 6 --max_epoch 30 --learning_rate 0.0002 \
  --batch_size 128 --seed 0 --if_prompt 1 --if_sim 0 --if_dur_loss 0 \
  --if_dur_emb 1 --if_lora 0 --dropout_p 0.5 --if_llm_poi 1 \
  --if_train 1 --save_dir acce_file/Xian_3
```

Check that the log identifies the Xi'an loader and the Xi'an grid. The training loop evaluates several partitions during each epoch. Use only validation scores to select weights. Reload the selected weights for the final Xi'an test result. The [final test call](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L441-L447) uses the model currently in memory.

## Zero-shot transfer from Xi'an to Chengdu

Keep the trained Xi'an weights and feature switches unchanged. Select [Chengdu](../user_config/chengdu.json) so the loader supplies Chengdu normalization constants and the KD-tree indexes Chengdu centroids. No optimizer updates should be performed on Chengdu data.

The command below requires a compatible Accelerate state in `acce_file/Xian_3`. The unmodified training script does not create that state. Check the [checkpoint requirements](#before-a-full-run) first.

```sh
accelerate launch --gpu_ids all --mixed_precision bf16 --num_processes 8 \
  run_model_NextlocLLM_MER.py --config_file user_config/chengdu \
  --llm_model gpt2 --num_layer 6 --learning_rate 0.0002 --batch_size 128 \
  --seed 0 --if_prompt 1 --if_sim 0 --if_dur_loss 0 --if_dur_emb 1 \
  --if_lora 0 --dropout_p 0.5 --if_llm_poi 1 --if_train 0 \
  --save_dir acce_file/Xian_3
```

Verify both the source checkpoint and the target grid in the run record. To evaluate the same checkpoint on Xi'an, use `--config_file user_config/xian` instead.

## Evaluation checks

The [coordinate evaluator](https://github.com/liuwj2000/NexelocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L159-L219) returns Hit@1, Hit@5, Hit@10 and mean projected distance. A valid ranking satisfies `0 <= Hit@1 <= Hit@5 <= Hit@10 <= 1`. Verify that each target index refers to a row of the active city's CSV and that the candidate grid has at least 20 rows, since the routine also queries 20 neighbours.

The evaluation loop accumulates local hits, sample counts and summed distances. It does not explicitly gather all processes' values. For distributed evaluation, combine per-sample outcomes across processes, remove any repeated examples introduced by distributed padding and divide by the number of unique evaluated examples. A main-process log alone does not establish the global score.

### Reported results for reference

These values come from the linked publications. They are provided for comparison and were not regenerated by the examples in this guide.

| Experiment | Hit@1 | Hit@5 | Hit@10 | Source |
| --- | ---: | ---: | ---: | --- |
| Xi'an supervised | 58.14% | 97.14% | 99.36% | [Workshop version, Table 1](https://arxiv.org/pdf/2410.09129v2#page=6) |
| Xi'an to Chengdu, zero-shot | 61.96% | 96.89% | 98.86% | [Earlier manuscript, Table 10](https://arxiv.org/pdf/2410.09129v1#page=19) |

The evaluations use different test cities and candidate sets. Compare each result with the matching split, grid, model configuration and publication version.
