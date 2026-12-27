# NextLocLLM code walkthrough

This guide traces a prediction using the GPT-2 settings in [traj_run.sh](../traj_run.sh). The source links point to the [implementation used for this guide](https://github.com/liuwj2000/NextLocLLM/tree/c6ea0efae745e46c5934aae96cd980999f57d325). For the input files, start with the [data guide](data_processing.md).

## Follow the call path

| Stage | Entry point | Responsibility |
| --- | --- | --- |
| Select mode | [run_model_NextlocLLM_MER.py](../run_model_NextlocLLM_MER.py) | Parse the command line, convert feature switches to Booleans and choose training (`--if_train 1`) or evaluation (`--if_train 0`). |
| Resolve settings | [ConfigParser](../libcity/config/config_parser.py) | Combine arguments, a city JSON file and LibCity defaults. The parser appends `.json` to `--config_file`. |
| Read examples | [Xi'an](../libcity/data/dataset/dataset_subclass/XianNextlocLLMDatasetMer.py) or [Chengdu](../libcity/data/dataset/dataset_subclass/ChengduNextlocLLMDatasetMer.py) | `get_data` aligns history, current context and labels by user and sample. `get_data_feature` returns normalization statistics and vocabulary sizes. |
| Encode and predict | [NextlocLLM_MER_lora](../libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py) | Combine trajectory features and an optional task prompt. Pass their embeddings through the backbone and predict coordinates. |
| Train and evaluate | [pipeline_NextlocLLM.py](../libcity/pipeline/pipeline_NextlocLLM.py) | Prepare the model and data with Accelerate, optimize the loss, retrieve candidates and compute hit rates. |

The Python identifiers preserve the capitalization in the code. The model is called **NextLocLLM** throughout the paper.

## Read a batch

The dataset classes call `load_history_data`, `load_content_data` and `load_content_data_true`. They return dictionaries or equivalent structures indexed by user and sample. [generate_dataloader_pad](../libcity/data/utils.py) combines the fields into a batch. The labels in the batch are kept separate from the model inputs.

For a batch of size `B`, the [input block](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L438-L503) selects the last 40 history records and takes the current sequence as provided. In the example configuration its length must be five.

| Batch keys | History shape | Current shape |
| --- | --- | --- |
| `history_loc`, `current_loc` | B × 40 × 2 | B × 5 × 2 |
| `history_day`, `current_day` | B × 40 | B × 5 |
| `history_hour`, `current_hour` | B × 40 | B × 5 |
| `history_dur`, `current_dur` | B × 40 | B × 5 |
| `history_poi`, `current_poi` | B × 40 × 5 | B × 5 × 5 |

The model reads the visit coordinates from `history_loc` and `current_loc`. The similarly named subzone fields are also loaded. The regression target is `target`, while the index for scoring is `target_idx`. The [file mapping](data_processing.md#files-read-by-each-loader) explains why these two labels have different types.

## Encode a visit

### Coordinates and time

[Normalize_loc and Normalize_dur](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L43-L95) use the city statistics provided by the loader. The coordinate transformation is applied independently to x and y.

```text
normalized coordinate = (coordinate - city mean) / city standard deviation
normalized duration   = (duration - minimum) / (maximum - minimum)
```

In the [feature projections](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L501-L532), `mer2vec` maps the coordinate pair to 128 features with the default arguments. Separate embedding tables encode the day and hour, and a linear layer projects the normalized duration. Each contributes 16 features. The semantic POI branch therefore starts with 128 + 16 + 16 + 16 = 176 features per visit.

### Place semantics

With `--if_llm_poi 1`, the model embeds [five category descriptions](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L201-L307) using the backbone's token embedding table. The GPT-2 branch expects 17 token positions per category. Inspect token lengths if changing the descriptions or tokenizer.

For a record with weights `[0.2, 0.5, 0.1, 0.2, 0.0]`, the commercial category contributes half of the weighted representation. The [POI block](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L537-L588) multiplies each description embedding by its category weight, sums across categories, flattens the token and embedding axes and projects the result to the backbone width. It uses different projections for history and current context.

With `--if_llm_poi 0`, a linear layer maps the numeric POI vector directly into features. That branch concatenates POI features with the other inputs. The active launch example uses the semantic branch.

### Sequence and prompt

[Feature fusion](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L630-L689) projects the 176 features through separate history and current layers. Each projected vector passes through `tanh` and receives the corresponding POI contribution. Concatenating the two sequences gives 45 visit embeddings.

With `--if_prompt 1`, the [prompt block](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L698-L735) prepends token embeddings describing the task and the two trajectory windows. If the prompt occupies `P` tokens and the backbone width is `D`, `predict` returns hidden states of shape `B × (P + 45) × D`. With the prompt disabled, `P` is zero.

## Predict a coordinate

[Backbone setup](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L168-L199) loads `openai-community/gpt2` and keeps the first `num_layer` blocks. With `--if_lora 0`, the [parameter selection block](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L341-L374) freezes the GPT-2 backbone, then re-enables parameters whose names contain `ln` or `wpe`. This leaves layer normalization and positional embeddings trainable along with the task-specific layers. An alternative branch configures LoRA.

[forward](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L405-L435) selects the final hidden state. In the coordinate path (`--if_sim 0`), `predict_loc` returns two normalized coordinates. The model reverses the city normalization and returns three tensors in order.

| Output | Shape | Used for |
| --- | --- | --- |
| `next_loc` | B × 2 | Normalized location prediction |
| `next_loc_denorm` | B × 2 | Location loss, candidate search and coordinate error |
| `next_dur` | B × 1 | Duration prediction in the loader's original units |

[calculate_loss](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/model/trajectory_loc_prediction/NextlocLLM_lora_MER.py#L762-L858) averages Euclidean distances between the predicted and true projected coordinates. It also computes duration mean squared error. With `--if_dur_loss 0`, duration remains an input feature, but only the location loss contributes to the objective. The `--if_sim 1` branch instead computes a distribution over candidate locations and uses a negative log-likelihood loss.

## Retrieve and score candidates

[vali_test](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L159-L219) queries a KD-tree built from the current city's candidate centroids. The training and evaluation paths both read `topk_file`. Change the grid together with the loader when moving between cities.

1. Use the **denormalized** output as the query. The grid and prediction must share the same projected coordinate system.
2. [top_k](https://github.com/liuwj2000/NextLocLLM/blob/c6ea0efae745e46c5934aae96cd980999f57d325/libcity/pipeline/pipeline_NextlocLLM.py#L40-L63) asks for the nearest rows. For `k = 1` it compares a single row to the target. For larger values it checks membership in a list.
3. Divide the number of hits by the number of evaluated samples. A target ranked fourth contributes to Hit@5 and Hit@10 but misses Hit@1. Try the [CPU example](../README.md#try-location-retrieval-on-cpu) to see this calculation.
4. Average the point-to-target Euclidean distance separately. This is projected coordinate error. It can change even if all candidate ranks stay the same.

The evaluator prints hits at 1, 5, 10 and 20. It returns Hit@1, Hit@5, Hit@10 and mean distance to the caller. The printed rates are fractions. Multiply by 100 when comparing them with percentage tables. For distributed runs, see [evaluation checks](reproduction.md#evaluation-checks) before interpreting the logs.
