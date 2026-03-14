#!/bin/bash

export GLOG_minloglevel=3
export HABITAT_SIM_LOG=quiet
export MAGNUM_LOG=quiet

split="val_seen"
sliding="True"
# MAIN_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export MAIN_ADDR
export LD_LIBRARY_PATH=/share/home/fjg/libs/usr/lib/x86_64-linux-gnu

python minav_bench/run.py  --run-type eval \
  --exp-config config/experiments/minav_lstm.yaml \
  habitat_baselines.num_environments=30 \
  habitat_baselines.tensorboard_dir=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/debug/tensorboard/dir/ \
  habitat_baselines.eval_ckpt_path_dir=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/train/il/checkpoint/dir/ckpt.26.pth \
  habitat_baselines.load_resume_state_config=False \
  habitat_baselines.eval.split=$split \
  habitat.simulator.habitat_sim_v0.allow_sliding=True

# srun --nodes=1 --ntasks=2 --cpus-per-task=27 --gres=gpu:2 python minav_bench/run.py --run-type train --exp-config config/experiments/minav_lstm.yaml habitat_baselines.num_environments=32 habitat_baselines.tensorboard_dir=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/$TENSORBOARD_DIR habitat_baselines.checkpoint_folder=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/$CHECKPOINT_DIR