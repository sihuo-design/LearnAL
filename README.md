# Learnable Coreset Selection for Graph Active Learning

Official implementation of **LearnAL**, accepted at TMLR.

> **Learnable Coreset Selection for Graph Active Learning**  
> Xueqi Ma, Xingjun Ma, Sarah Monazam Erfani, James Bailey  
> [[OpenReview]](https://openreview.net/pdf?id=ursw3nWq5K)

## Abstract

Graph Neural Networks (GNNs) have demonstrated their effectiveness in a variety of graph-based tasks. However, their performance heavily depends on the availability of a sufficient amount of labeled data, which is often costly to acquire in real-world applications. To tackle this, GNN-based Active Learning (AL) methods aim to enhance labeling efficiency by selecting the most informative nodes for labeling. However, existing methods often rely on heuristic or implicit approaches that fail to fully capture the influence of labeled data on unlabeled nodes, thereby limiting their adaptability across diverse graph types.

In this paper, we propose **LearnAL**, a **Learnable coreset labeling framework for graph Active Learning**. Unlike traditional heuristic-based methods, LearnAL explicitly models the correlations between labeled and unlabeled nodes using an attention architecture, linking these correlations directly to prediction performance. Leveraging global influence (attention) scores, LearnAL selects and labels samples that maximize representational diversity, enhancing sample coverage. We provide theoretical analysis demonstrating that this attention-based selection reduces the covering radius bound, improving prediction performance on unlabeled data.

## Overview

LearnAL operates in two stages:

1. **Coreset Selection** (`GT_select.py`): A Graph Transformer (GT_Core) explicitly models labeled–unlabeled node correlations via multi-head attention. It iteratively selects nodes that maximize representational diversity, with optional Laplacian or random-walk position encodings to capture structural information.

2. **GNN Training** (`main.py`): A downstream GNN (GCN, GAT, GraphSAGE, etc.) is trained using only the selected coreset as the labeled training set and evaluated on the held-out test set.

## Datasets

| Type | Datasets |
|------|---------|
| Homophilic | Cora, Citeseer, Pubmed |
| Heterophilic | Actor, Roman-Empire, Squirrel, Amazon-Ratings, Cornell, Penn94 |

## Installation

```bash
pip install -r requirements.txt
```

> Install `torch` and `torch-geometric` matching your CUDA version first.  
> See the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Usage

### Step 1: Coreset Selection

Run `GT_select.py` to select training nodes with GT_Core. Results are appended to `GT_Core_{dataset}_selected_nodes.json` (one JSON record per line per run).

```bash
python GT_select.py \
    --data cora \
    --pos_enc lpe \
    --start_method kmedoids \
    --start_num_ratio 0.3 \
    --grow_num_ratio 0.1 \
    --hidden_dim 256 \
    --seed 17
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | `cora` | Dataset: `cora`, `citeseer`, `pubmed`, `Actor`, `roman-empire`, `squirrel`, `amazon-ratings`, `Cornell`, `penn94` |
| `--pos_enc` | `lpe` | Position encoding: `lpe` (Laplacian eigenvectors), `rwpe` (random walk), `none` |
| `--start_method` | `kmedoids` | Initial labeled set strategy: `kmedoids`, `random`, `pagerank`, `max_degree` |
| `--start_num_ratio` | `0.3` | Fraction of the labeling budget used as the initial labeled set |
| `--grow_num_ratio` | `0.1` | Fraction of budget added per active learning round |
| `--hidden_dim` | `128` | GT_Core hidden dimension |
| `--num_layers` | `1` | Number of transformer layers |
| `--num_attn_heads` | `8` | Number of attention heads |
| `--epochs` | `200` | GT_Core training epochs per round |
| `--seed` | `17` | Random seed |

### Step 2: GNN Training

Train a GNN on the selected coreset. The `--seed`, `--start_method`, `--pos_enc`, `--start_num_ratio`, and `--grow_num_ratio` must match those used in Step 1.

```bash
python main.py \
    --data cora \
    --train_mask GT_Core \
    --model gcn \
    --pos_enc lpe \
    --start_method kmedoids \
    --start_num_ratio 0.3 \
    --grow_num_ratio 0.1 \
    --hidden_dim 64 \
    --seed 17
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | `cora` | Dataset name |
| `--train_mask` | `GT_Core` | Node selection method: `GT_Core`, `random`, `standard` |
| `--model` | `gcn` | GNN: `gcn`, `gat`, `graphsage`, `appnp`, `sgc`, `mlp`, `h2gcn`, `gprgnn` |
| `--pos_enc` | `lpe` | Must match Step 1 |
| `--start_method` | `kmedoids` | Must match Step 1 |
| `--start_num_ratio` | `0.3` | Must match Step 1 |
| `--grow_num_ratio` | `0.1` | Must match Step 1 |
| `--hidden_dim` | `64` | GNN hidden dimension |
| `--epochs` | `200` | GNN training epochs |
| `--lr` | `0.01` | Learning rate |
| `--seed` | `17` | Must match Step 1 |

### Running Full Experiments

```bash
# Step 1: Select coresets
bash scripts/run_selection.sh

# Step 2a: Train on homophilic datasets (Cora, Citeseer, Pubmed)
bash scripts/run_homophilic.sh

# Step 2b: Train on heterophilic datasets (Actor, Roman-Empire, Squirrel, ...)
bash scripts/run_heterophilic.sh
```

Results are written to per-dataset CSV files (e.g., `cora.csv`, `Actor.csv`).

## Code Structure

```
.
├── GT_select.py          # LearnAL coreset selection via GT_Core (proposed method)
├── main.py               # GNN training and evaluation on selected coreset
├── models.py             # GT_Core and GNN model definitions (GCN, GAT, ...)
├── load_data.py          # Dataset loading for 10+ graph benchmarks
├── selection_methods.py  # Node query utilities (attention-based, feature propagation)
├── kcenterGreedy.py      # k-Center Greedy sampler
├── config.py             # Default hyperparameters
├── data/
│   └── sampler.py        # Sequential batch sampler
├── scripts/
│   ├── run_selection.sh  # Reproduce coreset selection
│   ├── run_homophilic.sh # Reproduce homophilic dataset results
│   └── run_heterophilic.sh # Reproduce heterophilic dataset results
└── requirements.txt
```

## Pipeline

```
Graph Data
    │
    ▼
GT_select.py  (LearnAL coreset selection)
  ├── Initialize labeled set via k-medoids on propagated features
  ├── Train GT_Core: model labeled–unlabeled node correlations via attention
  ├── Query nodes with highest global influence scores
  └── Repeat until labeling budget is reached
    │
    ▼  GT_Core_{dataset}_selected_nodes.json
    │
main.py  (GNN training)
  ├── Load selected coreset as training mask
  ├── Train GNN (GCN / GAT / GraphSAGE / ...)
  └── Evaluate on test set
    │
    ▼  {dataset}.csv
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{ma2026learnable,
  title   = {Learnable Coreset Selection for Graph Active Learning},
  author  = {Ma, Xueqi and Ma, Xingjun and Erfani, Sarah and Bailey, James},
  journal = {Transactions on Machine Learning Research},
  year    = {2026}
}
```
