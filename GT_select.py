"""
GT_select.py — CoreActive node selection via Graph Transformer (GT_Core)

This script selects an informative coreset of training nodes using a Graph
Transformer model (GT_Core). It runs an iterative active learning loop:
  1. Initialize a labeled set using a chosen strategy (kmedoids, random, etc.)
  2. Train GT_Core on the current labeled set.
  3. Query the most informative unlabeled nodes based on attention scores.
  4. Repeat until the target coreset size is reached.

The final selected node indices are saved as a JSONL file:
    CoreActive_{dataset}_selected_nodes.json

Each line is a JSON object with keys:
    dataset, seed, start_method, pos_enc, hidden_dim,
    start_num, grow_num, test_acc, selected_nodes
"""

import argparse
import os
import time
import numpy as np
import random
import math
import json

import torch
import torch.nn.functional as F

from torch_geometric.transforms import AddLaplacianEigenvectorPE, AddRandomWalkPE
from torch_geometric.logging import log
from transformers.optimization import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from models import GT_Core
from selection_methods import query_samples, sample_mask, propagate, init_adj, pagerank
from sklearn_extra.cluster import KMedoids
from load_data import load_data

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="CoreActive: GT_Core coreset selection")

# Dataset
parser.add_argument("--data", type=str, default="cora",
                    help="Dataset name (cora, citeseer, pubmed, Actor, roman-empire, ...)")

# GT_Core model
parser.add_argument("--model", type=str, default="GT_Core")
parser.add_argument("--hidden_dim", type=int, default=128,
                    help="Hidden dimension of GT_Core")
parser.add_argument("--num_layers", type=int, default=1,
                    help="Number of transformer layers")
parser.add_argument("--num_attn_heads", type=int, default=8,
                    help="Number of attention heads")
parser.add_argument("--bottleneck", type=int, default=64,
                    help="Bottleneck dimension for key/value projection")
parser.add_argument("--ffn", action="store_true", default=True,
                    help="Use feed-forward network in transformer")
parser.add_argument("--residual", action="store_true", default=False,
                    help="Use residual connections in transformer")
parser.add_argument("--layer_norm", action="store_true", default=True,
                    help="Use layer normalization (recommended for node classification)")
parser.add_argument("--batch_norm", action="store_true",
                    help="Use batch normalization")
parser.add_argument("--weight_class", action="store_true",
                    help="Use class-weighted cross-entropy loss")
parser.add_argument("--dropout_attn", type=float, default=0.3,
                    help="Dropout rate on attention weights")
parser.add_argument("--dropout_ffn", type=float, default=0.3,
                    help="Dropout rate in feed-forward network")
parser.add_argument("--kv_conv", type=str, default="gcn",
                    help="Graph conv type for key/value transform: gcn, gin, linear")
parser.add_argument("--relax_attn", type=float, default=0.0,
                    help="Relaxed attention weight (0 = standard attention)")
parser.add_argument("--NN_prop", type=str, default="no_local",
                    help="Neighbor propagation mode in edge-to-node aggregation")
parser.add_argument("--add_self_loops", action="store_true", default=False,
                    help="Add self-loops to the graph")

# Position encoding
parser.add_argument("--pos_enc", type=str, default="lpe",
                    choices=["lpe", "rwpe", "none"],
                    help="Position encoding: lpe (Laplacian), rwpe (random walk), none")
parser.add_argument("--lpe_k", type=int, default=20,
                    help="Number of Laplacian eigenvectors for LPE")
parser.add_argument("--rw_walk", type=int, default=20,
                    help="Walk length for random walk position encoding")

# Active learning
parser.add_argument("--start_method", type=str, default="kmedoids",
                    choices=["kmedoids", "random", "pagerank", "max_degree"],
                    help="Strategy for building the initial labeled set")
parser.add_argument("--start_num_ratio", type=float, default=0.3,
                    help="Fraction of the training set used as the initial labeled set")
parser.add_argument("--grow_num_ratio", type=float, default=0.1,
                    help="Fraction of the initial set added per active learning round")
parser.add_argument("--grow_method", type=str, default="fts",
                    help="Query strategy used during node selection (fts, kcenter, ...)")
parser.add_argument("--order", type=int, default=10,
                    help="Propagation order for feature smoothing")
parser.add_argument("--drop_rate", type=float, default=0.1,
                    help="Feature drop rate during propagation")

# Training
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--opt", type=str, default="adamw", choices=["adam", "adamw"])
parser.add_argument("--lr_scheduler", type=str, default="cosine_w_warm",
                    choices=["cosine_w_warm", "linear_w_warm", "none"],
                    help="Learning rate scheduler")
parser.add_argument("--patience", type=int, default=20,
                    help="Number of warmup steps for the LR scheduler")
parser.add_argument("--weight_decay", type=float, default=0.0005)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--seed", type=int, default=17)

args = parser.parse_args()

# ---------------------------------------------------------------------------
# Device and reproducibility
# ---------------------------------------------------------------------------

if torch.cuda.is_available():
    args.device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    args.device = torch.device("mps")
else:
    args.device = torch.device("cpu")

os.environ["PYTHONHASHSEED"] = str(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
random.seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

# ---------------------------------------------------------------------------
# Load data and compute position encodings
# ---------------------------------------------------------------------------

data = load_data(args)

# Determine the target coreset size from the default training split
num_coreset = data.train_mask.sum().item()
if args.data in ["squirrel", "roman-empire", "Actor", "penn94"]:
    num_coreset = 600

args.start_num = math.ceil(args.start_num_ratio * num_coreset)
args.grow_num = math.ceil(args.grow_num_ratio * num_coreset)

if args.pos_enc == "lpe":
    print("=" * 50)
    print("Computing Laplacian Eigenvector Position Encoding...")
    t0 = time.time()
    AddLaplacianEigenvectorPE(k=args.lpe_k, attr_name=None)(data)
    print(f"Done in {time.time() - t0:.2f}s. Feature dim: {data.x.shape[1]}")

elif args.pos_enc == "rwpe":
    print("=" * 50)
    print("Computing Random Walk Position Encoding...")
    t0 = time.time()
    AddRandomWalkPE(walk_length=args.rw_walk, attr_name=None)(data)
    print(f"Done in {time.time() - t0:.2f}s. Feature dim: {data.x.shape[1]}")

else:
    print("No position encoding.")

# ---------------------------------------------------------------------------
# Build initial labeled set
# ---------------------------------------------------------------------------

# Candidate pool: all nodes not in val or test
candidate_indices = torch.where(
    (data.test_mask == False) & (data.val_mask == False)
)[0].numpy()

if args.start_method == "max_degree":
    # Select nodes with the highest degree
    degrees = torch.zeros(candidate_indices.shape[0])
    for i, node in enumerate(candidate_indices):
        degrees[i] = (data.edge_index[0] == node).sum()
    top_indices = torch.argsort(degrees, descending=True)
    labeled_set = candidate_indices[top_indices[:args.start_num].numpy()]

elif args.start_method == "kmedoids":
    # Build propagated features, then run k-medoids to find diverse representatives
    data.adj = init_adj(data)
    data = data.to(args.device)
    pro_features = propagate(data.x, data.adj, order=args.order, drop_rate=args.drop_rate)
    kmedoids = KMedoids(n_clusters=args.start_num, method="pam")
    kmedoids.fit(pro_features.cpu())
    labeled_set = kmedoids.medoid_indices_

elif args.start_method == "random":
    shuffled = candidate_indices.copy()
    np.random.shuffle(shuffled)
    labeled_set = shuffled[:args.start_num]

elif args.start_method == "pagerank":
    # Select top-ranked nodes by PageRank centrality
    pr_values = pagerank(data.edge_index.cpu(), num_nodes=data.num_nodes)
    sorted_indices = torch.argsort(pr_values, descending=True).cpu().numpy()
    labeled_set = sorted_indices[:args.start_num]

data.unlabeled_set = [x for x in candidate_indices if x not in labeled_set]
data.labeled_set = labeled_set
data.labeled_mask = sample_mask(labeled_set, data.y.shape[0])
data = data.to(args.device)

# ---------------------------------------------------------------------------
# Training and evaluation helpers
# ---------------------------------------------------------------------------

save_path = os.path.join("save", args.model, args.data, str(args.seed))
os.makedirs(save_path, exist_ok=True)


def save_checkpoint(state, filename):
    torch.save(state, filename)


def train():
    model.train()
    optimizer.zero_grad()
    out, _ = model(data, args)
    loss = F.cross_entropy(out[data.labeled_mask], data.y[data.labeled_mask])
    loss.backward()
    optimizer.step()
    if lr_scheduler is not None:
        lr_scheduler.step()
    return float(loss)


@torch.no_grad()
def test():
    model.eval()
    pred, _ = model(data, args)
    pred = pred.argmax(dim=-1)
    accs = []
    for mask in [data.labeled_mask, data.val_mask, data.test_mask]:
        accs.append(int((pred[mask] == data.y[mask]).sum()) / int(mask.sum()))
    return accs


@torch.no_grad()
def evaluate():
    """Return accuracy metrics and attention weights for query-set selection."""
    model.eval()
    pred, attn = model(data, args)
    pred = pred.argmax(dim=-1)
    accs = []
    for mask in [data.labeled_mask, data.val_mask, data.test_mask]:
        accs.append(int((pred[mask] == data.y[mask]).sum()) / int(mask.sum()))
    train_acc, val_acc, test_acc = accs
    print(f"  Train: {train_acc:.4f}  Val: {val_acc:.4f}  Test: {test_acc:.4f}")
    return train_acc, val_acc, test_acc, attn, pred

# ---------------------------------------------------------------------------
# Active learning loop
# ---------------------------------------------------------------------------

trial = 0
start_time = time.time()

while True:
    # --- Initialize model ---
    model = GT_Core(data, args).to(args.device)

    if args.opt == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

    if args.lr_scheduler == "cosine_w_warm":
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer, args.patience, args.epochs
        )
    elif args.lr_scheduler == "linear_w_warm":
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer, args.patience, args.epochs
        )
    else:
        lr_scheduler = None

    # --- Train ---
    best_val_acc = 0
    ckpt_path = os.path.join(save_path, "model_final.pth")
    for epoch in range(1, args.epochs + 1):
        loss = train()
        train_acc, val_acc, tmp_test_acc = test()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            test_acc = tmp_test_acc
            save_checkpoint(
                {
                    "epoch": epoch + 1,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                filename=ckpt_path,
            )
        log(Epoch=epoch, Loss=loss, Train=train_acc, Val=val_acc, Test=test_acc)

    # --- Evaluate and extract attention for query ---
    model.load_state_dict(
        torch.load(ckpt_path, map_location=args.device)["state_dict"]
    )
    _, _, test_acc, attn_query, pre_labels = evaluate()

    # Use ground-truth labels for already-labeled nodes
    pre_labels[data.labeled_set] = data.y[data.labeled_set]

    print(
        f"Trial {trial + 1} | Labeled: {len(data.labeled_set)} nodes | Test acc: {test_acc:.4f}"
    )

    # --- Check stopping condition ---
    if data.labeled_set.shape[0] >= num_coreset:
        elapsed = time.time() - start_time
        print(f"Coreset selection complete in {elapsed:.2f}s.")
        print(f"Selected {len(data.labeled_set)} nodes.")

        # Save selected nodes as a JSON record (one line per run)
        record = {
            "dataset": args.data,
            "seed": args.seed,
            "start_method": args.start_method,
            "pos_enc": args.pos_enc,
            "hidden_dim": args.hidden_dim,
            "start_num": args.start_num,
            "grow_num": args.grow_num,
            "test_acc": test_acc,
            "selected_nodes": data.labeled_set.tolist(),
        }
        json_fname = f"{args.model}_{args.data}_selected_nodes.json"
        with open(json_fname, "a") as f:
            json.dump(record, f)
            f.write("\n")
        print(f"Saved to {json_fname}")
        break

    # --- Query next batch of nodes ---
    args.grow_num = min(args.grow_num, num_coreset - data.labeled_set.shape[0])
    data = query_samples(args.model, data, attn_query, pre_labels, trial, args)
    print(f"Labeled set size after query: {data.labeled_set.shape[0]}")

    trial += 1
