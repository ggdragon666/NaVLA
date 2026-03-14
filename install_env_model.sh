conda create -n llava python=3.10 -y
conda activate llava
cd model/NaVLA
pip install -e ".[train]"
cd ../..
pip install -r requirements_model.txt