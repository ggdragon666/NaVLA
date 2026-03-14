#!/bin/bash
export LD_LIBRARY_PATH="/share/home/fjg/libs/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export PYTHONPATH="./:./model/NaVLA"
SEED=${SEED:-100}
CHUNK_ID=${1:-0}
CHUNK_NUM=${2:-1}
DEVICE=${3:-0}
POLICY=${4:-vla} # vla, vla_oracle_stop, random
TEMPERATURE=${5:-0.5}

## navla
CKPT=${6:-navla_stage3_v6.1}
CKPT_PATH="ckpt/navla/$CKPT"
OUTPUT_DIR="tmp/eval/$CKPT/""$POLICY""_temp$TEMPERATURE"

## navid
# POLICY=${4:-navid} # vla, vla_oracle_stop, random
# TEMPERATURE=${5:-0.5}
# CKPT=${6:-navid} # navla_stage3_text1_action5_lr1e-4
# CKPT_PATH="model/baselines/NaVid-VLN-CE/model_zoo/navid/navid_minav"
# OUTPUT_DIR="tmp/eval/$CKPT/""$POLICY""_temp$TEMPERATURE""_finetuned_seed$SEED"
echo "saving to $OUTPUT_DIR"

CUDA_VISIBLE_DEVICES=$DEVICE JUNK=$OUTPUT_DIR GLOG_minloglevel="3" MAGNUM_LOG="quiet" HABITAT_SIM_LOG="quiet" TF_CPP_MIN_LOG_LEVEL="3" OMP_NUM_THREADS="8" NCCL_IB_DISABLE="0" NCCL_IB_GID_INDEX="3" NCCL_SOCKET_IFNAME="ibs2" NCCL_DEBUG="INFO" NCCL_P2P_DISABLE="1" PYTHONWARNINGS="ignore" TOKENIZERS_PARALLELISM="false" ACCELERATE_CPU_AFFINITY="1" \
python run.py \
    --run-type eval \
    --exp-config minavbench/config/tasks/vla2.yaml\
    --single-env\
    --split-num $CHUNK_NUM\
    --split-id $CHUNK_ID\
    --model-path $CKPT_PATH\
    --result-path $OUTPUT_DIR\
    --policy $POLICY\
    --temperature $TEMPERATURE\
    --frames_upbound 10 \
    --split val_seen \
    --seed $SEED

echo "saving to $OUTPUT_DIR"