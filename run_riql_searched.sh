#!/bin/bash
# export CUDA_VISIBLE_DEVICES=0
export RESULT_PREFIX=/mnt/storage/iql_qldata_result/
export D4RL_DATA_PREFIX=/mnt/storage/d4rl_ql_data/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/mnt/storage/.mujoco/mujoco210/bin
sudo ln -s /usr/lib/x86_64-linux-gnu/libGL.so.1 /usr/lib/x86_64-linux-gnu/libGL.so

name_exp=${1:-"default"}
noexp=${2:-9}
expectile=${3:-0.7}
temperature=${4:-1.0}
q_layer=${5:-20}
q_dim=${6:-64}
nK=${7:-20}
ctx_len=${8:-20}
grad_norm=${9:-10.0}
retri_mode=${10:-"top_mean"}
seed=${11:-123}


case $noexp in
    1)
        python experiment_icql.py --seed $seed --trainer iql \
            --env halfcheetah --dataset medium-expert   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.5 --temperature 2 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    2)
        python experiment_icql.py --seed $seed --trainer iql \
            --env hopper --dataset medium-expert   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 1 \
            --use_discount  --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    3)
        python experiment_icql.py --seed $seed --trainer iql \
            --env walker2d --dataset medium-expert   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 1 \
            --use_discount  --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    4)
        python experiment_icql.py --seed $seed --trainer iql \
            --env halfcheetah --dataset medium   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.5 --temperature 1 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    5)
        python experiment_icql.py --seed $seed --trainer iql \
            --env hopper --dataset medium   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.5 --temperature 1 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode --dropout 0
        ;;
    6)
        python experiment_icql.py --seed $seed --trainer iql \
            --env walker2d --dataset medium   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 1 \
            --use_discount   --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    7)
        python experiment_icql.py --seed $seed --trainer iql \
            --env halfcheetah --dataset medium-replay   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 1 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode 
        ;;
    8)
        python experiment_icql.py --seed $seed --trainer iql \
            --env hopper --dataset medium-replay   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 2 \
            --use_discount   --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    9)
        python experiment_icql.py --seed $seed --trainer iql \
            --env walker2d --dataset medium-replay   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t3_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 1 \
            --use_discount  --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    10)
        python experiment_icql.py --seed $seed --trainer iql \
            --env pen --dataset human   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 2 \
            --use_discount  --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    11)
        python experiment_icql.py --seed $seed --trainer iql \
            --env pen --dataset cloned   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.9 --temperature 2 \
            --use_discount  --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    12)
        python experiment_icql.py --seed $seed --trainer iql \
            --env hammer --dataset human   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.5 --temperature 1 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    13)
        python experiment_icql.py --seed $seed --trainer iql \
            --env hammer --dataset cloned   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.9 --temperature 2 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    14)
        python experiment_icql.py --seed $seed --trainer iql \
            --env door --dataset human   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.5 --temperature 1 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    15)
        python experiment_icql.py --seed $seed --trainer iql \
            --env door --dataset cloned   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.7 --temperature 2 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    16)
        python experiment_icql.py --seed $seed --trainer iql \
            --env kitchen --dataset complete   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.9 --temperature 1 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    17)
        python experiment_icql.py --seed $seed --trainer iql \
            --env kitchen --dataset partial   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.9 --temperature 2 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    18)
        python experiment_icql.py --seed $seed --trainer iql \
            --env kitchen --dataset mixed   \
            --grad_norm $grad_norm \
            --exp_name ra2c_riql_${ctx_len}s${nK}r_kr_ql${q_layer}_qd${q_dim}_e07_t05_gn${grad_norm}_${name_exp} --save_path $RESULT_PREFIX    \
            --max_iters 200 --num_steps_per_iter 5000 --k_rewards --expectile 0.5 --temperature 1 \
            --use_discount --ctx_len $ctx_len --q_layer $q_layer --q_dim $q_dim --nK $nK --retri_mode $retri_mode
        ;;
    

esac