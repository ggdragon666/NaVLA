#!/bin/bash

export GLOG_minloglevel=3
export HABITAT_SIM_LOG=quiet
export MAGNUM_LOG=quiet

MAIN_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export MAIN_ADDR

TENSORBOARD_DIR="train/try/tensorboard/dir/"
CHECKPOINT_DIR="train/try/checkpoint/dir/"

export LD_LIBRARY_PATH=/share/home/fjg/libs/usr/lib/x86_64-linux-gnu
export MAIN_PORT=27775
export MAIN_ADDR=127.0.0.1 

# torchrun --nproc_per_node=2 --nnodes=1 minav_bench/run.py  --run-type train \
#   --exp-config config/experiments/minav_lstm.yaml \
#   habitat_baselines.num_environments=32 \
#   habitat_baselines.tensorboard_dir=${TENSORBOARD_DIR} \
#   habitat_baselines.checkpoint_folder=${CHECKPOINT_DIR} 

srun --nodes=1 --ntasks=2 --cpus-per-task=27 --gres=gpu:2 python minav_bench/run.py --run-type train --exp-config config/experiments/minav_lstm.yaml habitat_baselines.num_environments=32 habitat_baselines.tensorboard_dir=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/train_diff/tensorboard/dir/ habitat_baselines.checkpoint_folder=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/train_diff/checkpoint/dir/