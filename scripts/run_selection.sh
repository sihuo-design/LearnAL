#!/bin/bash
# Step 1: Run CoreActive (GT_Core) node selection
# This script runs GT_select.py to select training nodes using the Graph Transformer coreset selector.
# The selected node indices are saved as JSON files (e.g., CoreActive_cora_edgeprune_selected_nodes.json).

# --- GT_Core selection (main method) ---
for start_m in kmedoids; do
    for data in cora citeseer pubmed; do
        for start_num_ratio in 0.3; do
            for grow_num_ratio in 0.1; do
                for hidden_dim in 256; do
                    for seed in 17 18 19 20 21 22 23 24 25 26; do
                        for pos in lpe rwpe none; do
                            python GT_select.py \
                                --start_method $start_m \
                                --data $data \
                                --start_num_ratio $start_num_ratio \
                                --grow_num_ratio $grow_num_ratio \
                                --seed $seed \
                                --pos_enc $pos \
                                --hidden_dim $hidden_dim
                        done
                    done
                done
            done
        done
    done
done


