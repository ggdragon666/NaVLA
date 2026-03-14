# !/bin/bash
set -e

# Better to use `$ source install_env.sh`
cd minavbench
conda create -n minavbench python=3.9 cmake=3.14.0 -y
conda activate minavbench

# 1. Install habitat-sim
cd third_party
git clone https://github.com/facebookresearch/habitat-sim.git
cd habitat-sim
git checkout v0.2.3
pip install -r requirements.txt
pip install scipy==1.13.1 numba==0.60.0 matplotlib==3.9.2
# make sure installed libglu1-mesa-dev (apt-get install libglu1-mesa-dev libegl1-mesa-dev)
python setup.py install --headless --audio

# 2. Install habitat-lab
cd ../
git clone https://github.com/facebookresearch/habitat-lab.git
cd habitat-lab
git checkout v0.2.3
pip install -e habitat-lab  # "pip install -e ." if tag is v0.2.2
pip install -e habitat-baselines

# 3. Install goat-bench
cd ../
git clone https://github.com/Ram81/goat-bench.git
cd goat-bench
pip install -r requirements.txt
pip install -e .
pip install git+https://github.com/openai/CLIP.git
pip install ftfy regex tqdm GPUtil trimesh seaborn timm scikit-learn einops moviepy==1.0.3 opencv-python==4.6.0.66
git clone  https://github.com/facebookresearch/eai-vc.git
cd eai-vc
pip install -e vc_models/
# maybe has issues [https://github.com/Ram81/goat-bench/issues/5] [salesforce-lavis 1.0.2 requires timm==0.4.12, but you have timm 0.6.11 which is incompatible.]

# 4. Install Soundspaces2.0
cd ../..
git clone https://github.com/facebookresearch/sound-spaces.git
cd sound-spaces
pip install -e .

pip install transformers==4.45.0
pip install plyfile
pip install accelerate==0.26.0
pip install -U g4f[all]
pip install fastdtw==0.3.4