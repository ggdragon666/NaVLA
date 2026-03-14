#!/bin/bash

export GLOG_minloglevel=3
export HABITAT_SIM_LOG=quiet
export MAGNUM_LOG=quiet

split="val_seen"
sliding="True"
MAIN_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export MAIN_ADDR
export LD_LIBRARY_PATH=/share/home/fjg/libs/usr/lib/x86_64-linux-gnu

python minav_bench/run.py --run-type eval --exp-config config/experiments/hight_level.yaml habitat_baselines.num_environments=35 habitat_baselines.tensorboard_dir=/share/home/tanmingkui_yangyifan/lch/NaVLA/minavbench/third_party/minav-bench/debug/tensorboard/dir/ habitat_baselines.load_resume_state_config=False habitat_baselines.eval.use_ckpt_config=False habitat_baselines.eval.split=$split  habitat_baselines.eval.should_load_ckpt=False habitat_baselines.should_load_agent_state=False habitat.simulator.habitat_sim_v0.allow_sliding=$sliding habitat.task.type=MinavOracleStop
