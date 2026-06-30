#!/bin/bash
# Step 2a: Train GNN on homophilic datasets (Cora, Citeseer, Pubmed)
# using nodes selected in Step 1. Requires the selection JSON files to exist.
# Results are appended to per-dataset CSV files.

for data in cora citeseer pubmed; do
    for model in gcn gat graphsage appnp; do
        for method in GT_Core random; do
            for start_num_ratio in 0.3; do
                for grow_num_ratio in 0.1; do
                    for seed in 17 18 19 20 21 22 23 24 25 26; do
                        python main.py \
                            --seed $seed \
                            --data $data \
                            --train_mask $method \
                            --start_num_ratio $start_num_ratio \
                            --grow_num_ratio $grow_num_ratio \
                            --model $model \
                            --hidden_dim 64 \
                            --select_dim 256 \
                            --pos_enc lpe
                    done
                done
            done
        done
    done
done
