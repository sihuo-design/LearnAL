#!/bin/bash
# Step 2b: Train GNN on heterophilic datasets
# (Actor, roman-empire, squirrel, amazon-ratings, Cornell, Penn94)
# Results are appended to per-dataset CSV files.

for data in Actor roman-empire squirrel amazon-ratings Cornell; do
    for model in gcn gat h2gcn gprgnn; do
        for method in GT_Core random; do
            for start_num_ratio in 0.1; do
                for grow_num_ratio in 0.1; do
                    for seed in 17 18 19 20 21 22 23 24 25 26; do
                        python main.py \
                            --seed $seed \
                            --data $data \
                            --train_mask $method \
                            --start_num_ratio $start_num_ratio \
                            --grow_num_ratio $grow_num_ratio \
                            --model $model \
                            --hidden_dim 128 \
                            --select_dim 256 \
                            --pos_enc lpe
                    done
                done
            done
        done
    done
done

# Penn94 (large heterophilic social network)
for model in gcn h2gcn gprgnn; do
    for method in GT_Core random; do
        for seed in 17 18 19 20 21 22 23 24 25 26; do
            python main.py \
                --seed $seed \
                --data penn94 \
                --train_mask $method \
                --start_num_ratio 0.1 \
                --grow_num_ratio 0.1 \
                --model $model \
                --hidden_dim 128 \
                --select_dim 64 \
                --pos_enc lpe
        done
    done
done
