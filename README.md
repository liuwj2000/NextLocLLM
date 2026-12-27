# Official code for NextLocLLM

**NextLocLLM: Location Semantics Modeling and Coordinate-Based Next Location Prediction with LLMs**

[Paper](https://arxiv.org/abs/2410.09129v2) · [STIntelligence at CIKM 2025](https://stintelligence.github.io/) · [Citation](#citation)

NextLocLLM predicts where a person will go next from their past visits and recent movements. It combines coordinates, time, stay duration and the types of places nearby. A language model predicts a point in the city. A nearest-neighbour search then turns that point into a ranked list of candidate locations. For transfer to a new city, the search uses that city's candidate locations.

## Start here

| Goal | Guide |
| --- | --- |
| Find the Xi'an and Chengdu data and understand one training sample | [Data sources and preprocessing](docs/data_processing.md) |
| Trace a batch from the city loader through GPT-2 to the ranked predictions | [Code walkthrough](docs/code_walkthrough.md) |
| Set up supervised prediction in Xi'an or zero-shot transfer to Chengdu | [Reproduction guide](docs/reproduction.md) |

The repository contains the model, two city loaders, training and evaluation routines, and example configurations. The small example below runs on CPU with Python 3 alone. To train the model, you also need processed trajectories, candidate grids and a compatible training environment. Review the [run requirements](docs/reproduction.md#what-you-need) before starting a GPU job.

## Try location retrieval on CPU

Clone the repository and start Python from its root. The GitHub address retains the original repository spelling.

```sh
git clone https://github.com/liuwj2000/NexelocLLM.git
cd NexelocLLM
python
```

Suppose the model predicts a point near the second grid cell. Does the correct cell appear among its nearest neighbours? Paste the following block into Python. It reads the Xi'an configuration and ranks 12 synthetic centroids by squared Euclidean distance.

```python
import json
from pathlib import Path

config = json.loads(Path("user_config/xian.json").read_text(encoding="utf-8"))
cells = [(100 * i, 0) for i in range(12)]
queries = [(110, 10), (220, 10), (320, 10)]
targets = [1, 4, 7]

def nearest(x, y):
    return sorted(range(len(cells)),
                  key=lambda i: (cells[i][0] - x)**2 + (cells[i][1] - y)**2)

rankings = [nearest(x, y) for x, y in queries]
print(config["dataset_class"])
print("First query, nearest five rows", rankings[0][:5])
for k in config["topk"]:
    hits = sum(t in rows[:k] for t, rows in zip(targets, rankings))
    print(f"Hit@{k} = {hits}/{len(targets)}")

```

Expected output

```text
XianNextlocLLMDatasetMer
First query, nearest five rows [1, 2, 0, 3, 4]
Hit@1 = 1/3
Hit@5 = 2/3
Hit@10 = 3/3
```

For the second query, row 2 is closest and the correct row 4 ranks fourth. It counts as a hit at 5 and 10. The [evaluation code](docs/code_walkthrough.md#retrieve-and-score-candidates) uses a SciPy KD-tree to perform this search on the city grid. This example illustrates the ranking and scoring rule with fixed predictions. It does not train a model.

## Repository structure

```text
.
├── README.md
├── docs/
│   ├── data_processing.md
│   ├── code_walkthrough.md
│   └── reproduction.md
├── run_model_NextlocLLM_MER.py       # Training and evaluation entry point
├── traj_run.sh                       # Distributed Xi'an training example
├── user_config/                      # City-specific loader and grid settings
└── libcity/
    ├── config/                       # Configuration parser and defaults
    ├── data/dataset/dataset_subclass/ # Xi'an and Chengdu loaders
    ├── model/trajectory_loc_prediction/ # NextLocLLM and baseline models
    └── pipeline/                     # Optimization, retrieval and evaluation
```

## Data availability

| City | Source | Code in this repository |
| --- | --- | --- |
| Xi'an | [SynMob](https://github.com/Applied-Machine-Learning-Lab/SynMob) | [Xi'an loader](libcity/data/dataset/dataset_subclass/XianNextlocLLMDatasetMer.py) and [configuration](user_config/xian.json) |
| Chengdu | [SynMob](https://github.com/Applied-Machine-Learning-Lab/SynMob) | [Chengdu loader](libcity/data/dataset/dataset_subclass/ChengduNextlocLLMDatasetMer.py) and [configuration](user_config/chengdu.json) |
| Japan | [YJMob100K access request](https://zenodo.org/records/13237029) | No dedicated loader included |
| Singapore | Private mobility records | No records or dedicated loader included |

SynMob provides synthetic GPS trips. The two loaders expect precomputed history, context and target files, plus a separate grid CSV. See the [file inventory](docs/data_processing.md#files-read-by-each-loader) and [input check](docs/data_processing.md#check-the-local-files).

## Experiments

- [Supervised prediction in Xi'an](docs/reproduction.md#supervised-prediction-in-xian) uses Xi'an training and validation data and scores predictions on held-out Xi'an samples.
- [Zero-shot transfer from Xi'an to Chengdu](docs/reproduction.md#zero-shot-transfer-from-xian-to-chengdu) keeps the learned weights fixed and uses Chengdu coordinates and candidate centroids for evaluation. The Chengdu experiment appears in [the earlier manuscript, Table 10](https://arxiv.org/pdf/2410.09129v1#page=19).

## Citation

If you use NextLocLLM in your research, please cite our [STIntelligence 2025 workshop paper](https://arxiv.org/abs/2410.09129v2).

```bibtex
@inproceedings{liu2025nextlocllm,
  title     = {{NextLocLLM}: Location Semantics Modeling and Coordinate-Based Next Location Prediction with {LLMs}},
  author    = {Liu, Shuai and Cao, Ning and Chen, Yile and Jiang, Yue and Jagadeesh, George Rosario and Cong, Gao},
  booktitle = {International Workshop on Spatio-Temporal Data Intelligence and Foundation Models (STIntelligence at CIKM 2025)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2410.09129v2}
}
```

If you also use the Xi'an or Chengdu trajectories, please cite the [SynMob dataset paper](docs/data_processing.md#synmob-citation).
