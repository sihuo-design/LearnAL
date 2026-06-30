"""
main.py — GNN training and evaluation with CoreActive-selected training nodes

This script trains a GNN (GCN, GAT, GraphSAGE, etc.) on a node classification
task using a training set selected by the CoreActive coreset selector (GT_select.py).
The selected node indices are loaded from a JSONL file produced by GT_select.py.

Usage example:
    # Step 1: select coreset (run GT_select.py first)
    python GT_select.py --data cora --pos_enc lpe --seed 17

    # Step 2: train GNN on the selected nodes
    python main.py --data cora --train_mask GT_Core --model gcn --pos_enc lpe --seed 17
"""

import argparse
import os
import time
import numpy as np
import random
import json
import csv
import math

import torch
import torch.nn.functional as F
from torch_geometric.logging import log
from torch_geometric.utils import dropout_edge

from models import GCNNet, MLP, SGCNet, APPNPNet, GATNet, HGCN, GPRGNN, GraphSAGE
from load_data import load_data

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="CoreActive GNN training")

# Dataset and training nodes
parser.add_argument("--data", type=str, default="cora",
                    help="Dataset name")
parser.add_argument("--train_mask", type=str, default="GT_Core",
                    choices=["GT_Core", "random", "standard"],
                    help="Method used to select training nodes")
parser.add_argument("--start_method", type=str, default="kmedoids",
                    help="Initialization strategy used during GT_Core selection "
                         "(must match the value used in GT_select.py)")
parser.add_argument("--pos_enc", type=str, default="lpe",
                    choices=["lpe", "rwpe", "none"],
                    help="Position encoding used during GT_Core selection "
                         "(must match the value used in GT_select.py)")
parser.add_argument("--start_num_ratio", type=float, default=0.3,
                    help="Fraction of training set used as initial labeled set "
                         "(must match the value used in GT_select.py)")
parser.add_argument("--grow_num_ratio", type=float, default=0.1,
                    help="Fraction added per active learning round "
                         "(must match the value used in GT_select.py)")

# GNN model
parser.add_argument("--model", type=str, default="gcn",
                    choices=["gcn", "gat", "graphsage", "mlp", "sgc",
                             "appnp", "h2gcn", "gprgnn"],
                    help="GNN architecture to train")
parser.add_argument("--hidden_dim", type=int, default=64,
                    help="GNN hidden layer dimension")
parser.add_argument("--select_dim", type=int, default=256,
                    help="Hidden dim used during GT_Core selection (recorded in CSV only)")

# Training hyperparameters
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--weight_decay", type=float, default=0.0005)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--seed", type=int, default=18)
parser.add_argument("--dropedge_rate", type=float, default=0.1,
                    help="Edge dropout rate applied at train time")

# Ablation: fix the coreset size manually
parser.add_argument("--ablation", action="store_true",
                    help="Override coreset size with --num_coreset")
parser.add_argument("--num_coreset", type=int, default=10,
                    help="Fixed coreset size when --ablation is set")

# Model-specific arguments
parser.add_argument("--gprgnn_alpha", type=float, default=0.1)
parser.add_argument("--gprgnn_k", type=int, default=10)
parser.add_argument("--h2gcn_dropout", type=float, default=0.1)

args = parser.parse_args()

# ---------------------------------------------------------------------------
# Device and reproducibility
# ---------------------------------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# Fix seed before data loading for reproducibility
os.environ["PYTHONHASHSEED"] = str(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
random.seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

data = load_data(args).to(device)

# Apply edge dropout for robustness (matches the setting used during selection)
data.edge_index, _ = dropout_edge(data.edge_index, p=args.dropedge_rate,
                                  force_undirected=True)

# Determine the target coreset size
num_coreset = data.train_mask.sum().item()
if args.data in ["Actor", "roman-empire", "squirrel", "penn94"]:
    num_coreset = 600
args.start_num = math.ceil(args.start_num_ratio * num_coreset)
args.grow_num = math.ceil(args.grow_num_ratio * num_coreset)

if args.ablation:
    num_coreset = args.num_coreset

# ---------------------------------------------------------------------------
# Select training nodes
# ---------------------------------------------------------------------------

def load_coreset_from_json(model_name):
    """Load the selected node indices from a JSONL file produced by GT_select.py.

    Matches the record with the same seed, start_method, and pos_enc to
    ensure the correct selection run is used.
    """
    fname = f"{model_name}_{args.data}_selected_nodes.json"
    with open(fname, "r") as f:
        for line in f:
            record = json.loads(line.strip())
            if (record["seed"] == args.seed
                    and record["start_method"] == args.start_method
                    and record["pos_enc"] == args.pos_enc):
                return record["selected_nodes"]
    raise ValueError(
        f"No matching record found in {fname} for "
        f"seed={args.seed}, start_method={args.start_method}, pos_enc={args.pos_enc}"
    )


if args.train_mask == "GT_Core":
    idx_train_all = load_coreset_from_json(args.train_mask)
    idx_train = idx_train_all[:num_coreset]
    idx_train = torch.LongTensor(idx_train).to(device)
    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool).to(device)
    data.train_mask[idx_train] = True

elif args.train_mask == "random":
    # Randomly sample from nodes not in val or test split
    candidate = torch.where(
        (data.test_mask == False) & (data.val_mask == False)
    )[0].cpu().numpy()
    np.random.shuffle(candidate)
    idx_train = candidate[:num_coreset]
    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool).to(device)
    data.train_mask[torch.LongTensor(idx_train).to(device)] = True

elif args.train_mask == "standard":
    # Use the default dataset split as-is
    pass

# ---------------------------------------------------------------------------
# Build GNN model
# ---------------------------------------------------------------------------

model_map = {
    "gcn": GCNNet,
    "mlp": MLP,
    "sgc": SGCNet,
    "appnp": APPNPNet,
    "graphsage": GraphSAGE,
    "gat": GATNet,
    "h2gcn": HGCN,
    "gprgnn": GPRGNN,
}
model = model_map[args.model](data, args).to(device)
optimizer = torch.optim.Adam(
    model.parameters(), lr=args.lr, weight_decay=args.weight_decay
)

# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train():
    model.train()
    optimizer.zero_grad()
    out = model(data)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return float(loss)


@torch.no_grad()
def test():
    model.eval()
    pred = model(data).argmax(dim=-1)
    accs = []
    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        accs.append(int((pred[mask] == data.y[mask]).sum()) / int(mask.sum()))
    return accs


save_path = os.path.join("save", args.model, args.data, str(args.seed))
os.makedirs(save_path, exist_ok=True)
ckpt_path = os.path.join(save_path, "model_final.pth")

best_val_acc = test_acc = 0
times = []
for epoch in range(1, args.epochs + 1):
    t0 = time.time()
    loss = train()
    train_acc, val_acc, tmp_test_acc = test()
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        test_acc = tmp_test_acc
        torch.save(
            {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            ckpt_path,
        )
    log(Epoch=epoch, Loss=loss, Train=train_acc, Val=val_acc, Test=test_acc)
    times.append(time.time() - t0)

# Load the best checkpoint and evaluate
model.load_state_dict(
    torch.load(ckpt_path, map_location=device)["state_dict"]
)
train_acc, val_acc, test_acc = test()
print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")
log(Epoch=epoch, Loss=loss, Train=train_acc, Val=val_acc, BestTest=test_acc)

# ---------------------------------------------------------------------------
# Save results to CSV
# ---------------------------------------------------------------------------

row = [
    args.model, args.seed, args.data, args.lr, args.hidden_dim,
    args.train_mask, args.start_method, args.select_dim,
    args.start_num, args.grow_num, args.pos_enc, test_acc, num_coreset,
]

csv_file = f"{args.data}.csv"
with open(csv_file, "a", encoding="utf-8", newline="") as f:
    csv.writer(f).writerow(row)
