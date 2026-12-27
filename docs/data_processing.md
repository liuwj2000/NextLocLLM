# NextLocLLM data sources and preprocessing

This guide describes the inputs to the [Xi'an loader](../libcity/data/dataset/dataset_subclass/XianNextlocLLMDatasetMer.py) and [Chengdu loader](../libcity/data/dataset/dataset_subclass/ChengduNextlocLLMDatasetMer.py). Both loaders start from prepared examples. The repository does not include the original scripts that converted raw trips into these examples.

## Obtain the data

| Study area | Source | Access and scope |
| --- | --- | --- |
| Xi'an and Chengdu | [SynMob project](https://yuanshao.me/SynMob/) · [Download instructions and format](https://github.com/Applied-Machine-Learning-Lab/SynMob) | Select the synthetic GPS trips and corresponding attributes for each city. The source describes the trip-level files separately from the point sequences. |
| Japan | [YJMob100K](https://zenodo.org/records/13237029) | Request access through the dataset record. A Japan-specific loader is outside this release. |
| Singapore | Private mobility observations | The observations are not distributed here. The two-city example requires no Singapore data. |

SynMob is the source of the Xi'an and Chengdu trajectories. It does not supply the complete NextLocLLM training batches. A GPS point, a visit and a candidate location represent different things. The following steps explain how they relate and which choices must be recorded when preparing a new dataset.

## Build a sample

### 1. Define visits and splits

Keep each trip aligned with its attributes. A GPS point gives a longitude and latitude, while a visit also needs a time, duration and location assignment. Document how trips are grouped into sequences, how points are aggregated into visits and how observation times are derived. The public loaders assume this work has already been done.

The study uses a 70% training, 10% validation and 20% test split. The loaders read all three partitions from disk. Changing `train_rate` in a JSON file will not resplit those files. Preserve the original partition membership if available. For a new split, report the split unit, ordering and overlap policy. Keep future targets out of the input windows.

### 2. Define the candidate grid

Use a stable ordering of candidate locations within each city. The pipeline reads the following two columns directly from the CSV specified by `topk_file`.

| Column | Meaning |
| --- | --- |
| `mercator_x_subzone` | Web Mercator x-coordinate of the candidate centroid |
| `mercator_y_subzone` | Web Mercator y-coordinate of the candidate centroid |

Use a common coordinate system for visits, continuous target coordinates and centroids. When starting from WGS 84 longitude and latitude in degrees, a Web Mercator projection (EPSG:3857) produces x and y. Keep longitude first. Check the source coordinate reference system before projecting, and avoid projecting values that are already in Web Mercator.

The KD-tree returns **zero-based CSV row positions**. If the fourth data row has an external location ID of 920, its `target_idx` is 3. Sorting or filtering the CSV after creating labels changes this mapping. Rebuild the labels if the row order changes.

### 3. Attach time, duration and place features

Encode day of week in 0–6 and hour in 0–23. Use the same day convention and time zone across a city's splits. Keep durations in the units used to compute the loader's minimum and maximum. Both city classes contain fixed coordinate means, standard deviations and duration bounds in `get_data`. The model applies normalization internally.

For each location, aggregate points of interest (POIs) by category. In the semantic branch, the values weight five category descriptions in this order.

| Position | Category | Examples |
| ---: | --- | --- |
| 0 | Entertainment | Recreation, sightseeing |
| 1 | Commercial | Shopping, dining, financial services |
| 2 | Education | Schools, cultural institutions |
| 3 | Public Service | Healthcare, transport, public facilities |
| 4 | Residential | Housing, accommodation |

For example, a location with category counts `[2, 5, 1, 2, 0]` has relative frequencies `[0.2, 0.5, 0.1, 0.2, 0.0]`. Save the POI source, category mapping and treatment of cells with no POIs. The original city-specific POI tables and matching rules are not bundled. The loader reads the resulting vectors from the trajectory files, while the retrieval step reads the grid CSV.

### 4. Align history, current context and label

For a prediction immediately after record 45, a simple example uses records 1–40 as history, 41–45 as current context and 46 as the label. This illustrates alignment for a single window. The reference model slices history to its last 40 visits and expects the current array to contain five visits. Its semantic POI branch reshapes tensors using those lengths. Provide rectangular arrays for all samples in a batch.

| Feature | Per history sample | Per current sample | Label |
| --- | --- | --- | --- |
| Projected coordinates | 40 × 2 | 5 × 2 | Two coordinates for `target` |
| Day and hour | 40 values each | 5 values each | No future day or hour input |
| Duration | 40 values | 5 values | One `target_dur` |
| POI frequencies | 40 × 5 | 5 × 5 | No future POI input |
| Candidate identity | Aligned subzone IDs | Aligned subzone IDs | One integer `target_idx` |

## Files read by each loader

Run from the repository root. The default data directory is a **sibling** of the clone.

```text
workspace/
├── NexelocLLM/
│   ├── libcity/
│   └── user_config/
└── data/gridize_notebooks/
    ├── XIAN/
    │   ├── xian_poi_norm_grid.csv
    │   └── llmmob/
    └── CHENGDU/
        ├── chengdu_poi_norm_grid.csv
        └── llmmob/
```

For each split in `train`, `vali` and `test`, the corresponding `llmmob/` directory needs 18 files. The example names below show the validation split. The suffix is `vali`, including for Chengdu.

| Filename pattern | Fields replacing `{field}` | Example |
| --- | --- | --- |
| `history_{field}_{split}.pkl` | `data`, `data_subzone`, `subzone_id`, `day`, `hour`, `dur`, `poi` | `history_data_vali.pkl` |
| `context_{field}_{split}.pkl` | Same seven fields | `context_poi_vali.pkl` |
| `context_true_{field}_{split}.pkl` | `data`, `data_subzone`, `dur`, `data_idx` | `context_true_data_idx_vali.pkl` |

Each file is indexed first by user or sequence key and then by sample number. Keep the keys and sample order identical across fields for a split. For a given key and index, `context_true_data` supplies the continuous target, `context_true_data_subzone` supplies the associated subzone coordinates, and `context_true_data_idx` gives the candidate row. The loaders iterate from sample index **1** for training and validation and from **0** for testing. Inspect the first item of each sequence before comparing sample counts.

## Check the local files

Run this Python 3 snippet from the repository root. It checks paths and CSV headers without loading any pickle contents. Only deserialize files from a trusted source.

```python
import csv
import json
from pathlib import Path

fields = ("data", "data_subzone", "subzone_id", "day", "hour", "dur", "poi")
groups = {"history": fields, "context": fields,
          "context_true": ("data", "data_subzone", "dur", "data_idx")}
columns = {"mercator_x_subzone", "mercator_y_subzone"}
for city in ("xian", "chengdu"):
    cfg = json.loads(Path(f"user_config/{city}.json").read_text(encoding="utf-8"))
    grid = Path(cfg["topk_file"])
    folder = Path("../data/gridize_notebooks") / city.upper() / "llmmob"
    files = [folder / f"{prefix}_{field}_{split}.pkl"
             for split in ("train", "vali", "test")
             for prefix, names in groups.items() for field in names]
    missing = [p for p in files if not p.is_file()]
    print(city, len(missing), "missing out of", len(files))
    if grid.is_file():
        with grid.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        print("Missing grid columns", sorted(columns.difference(header)))
    else:
        print("Missing grid", grid.name)
```

Expected output on a fresh clone without sibling datasets

```text
xian 54 missing out of 54
Missing grid xian_poi_norm_grid.csv
chengdu 54 missing out of 54
Missing grid chengdu_poi_norm_grid.csv
```

A prepared city should show zero missing files and an empty list of missing columns. This check does not validate sample alignment. For each city also verify that each label is a valid grid row, all coordinates are finite and the grid ordering matches the label construction.

For exact replication, the original visit construction, grid definitions, POI mapping, normalization statistics, split membership and serialized samples matter. Keep these choices with any newly generated inputs. Continue to [the reproduction guide](reproduction.md) for the model settings.

## SynMob citation

The [NeurIPS 2023 dataset paper](https://papers.neurips.cc/paper_files/paper/2023/hash/4786c0d1b9687a841bc579b0b8b01b8e-Abstract-Datasets_and_Benchmarks.html) describes the source of both city datasets.

```bibtex
@inproceedings{zhu2023synmob,
  title     = {{SynMob}: Creating High-Fidelity Synthetic {GPS} Trajectory Dataset for Urban Mobility Analysis},
  author    = {Zhu, Yuanshao and Ye, Yongchao and Wu, Ying and Zhao, Xiangyu and Yu, James},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {22961--22977},
  year      = {2023},
  url       = {https://papers.neurips.cc/paper_files/paper/2023/hash/4786c0d1b9687a841bc579b0b8b01b8e-Abstract-Datasets_and_Benchmarks.html}
}
```
