#!/bin/bash

export GLOG_minloglevel=3
export HABITAT_SIM_LOG=quiet
export MAGNUM_LOG=quiet

MAIN_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export MAIN_ADDR

TENSORBOARD_DIR="train/language/tensorboard/dir/"
CHECKPOINT_DIR="train/language/checkpoint/dir/"

export LD_LIBRARY_PATH=/share/home/fjg/libs/usr/lib/x86_64-linux-gnu
export MAIN_PORT=27775
export MAIN_ADDR=127.0.0.1 

srun --nodes=1 --ntasks=1 --cpus-per-task=27 --gres=gpu:1 python minav_bench/run.py --run-type train --exp-config config/experiments/minav_lstm_language.yaml habitat_baselines.num_environments=32 habitat_baselines.tensorboard_dir=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/$TENSORBOARD_DIR habitat_baselines.checkpoint_folder=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/$CHECKPOINT_DIR

# torchrun --nproc_per_node=1 --master_port=15244 --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 minav_bench/run.py --run-type train --exp-config config/experiments/minav_lstm_language.yaml habitat_baselines.num_environments=40 habitat_baselines.tensorboard_dir=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/$TENSORBOARD_DIR habitat_baselines.checkpoint_folder=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/$CHECKPOINT_DIR