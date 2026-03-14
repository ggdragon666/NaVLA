<!-- [![Gradio](https://img.shields.io/badge/Gradio-Online%20Demo-blue)](http://103.170.5.190:7860/)
[![Open in OpenXLab](https://cdn-static.openxlab.org.cn/app-center/openxlab_app.svg)](https://openxlab.org.cn/apps/detail/openxlab-app/LISA) -->

# NaVLA$^2$: A Vision-Language-Audio-Action Model for Multimodal Instruction Navigation

<!-- <font size=7><div align='center'><b>NaVLA$^2$</b>: Large <b>L</b>anguage <b>I</b>nstructed <b>S</b>egmentation <b>A</b>ssistant</div></font> -->

<!-- <font size=7><div align='center' > <a href=https://arxiv.org/pdf/2308.00692.pdf>**Paper**</a> | <a href="https://huggingface.co/xinlai">**Models**</a> | [**Training**](#training) | [**Inference**](#inference) | [**Local Deployment**](#deployment) | [**Dataset**](#dataset) | <a href="">**Online Demo**</a></div></font> -->

<!-- <p align="center"> <img src="imgs/teaser.jpg" width="100%"> </p> -->

## 🏠 Introduction

This repository contains the implementation of **NaVLA$^2$** and the **MINav** benchmark generation tools.

**NaVLA$^2$** is a vision-language-audio-action model to achieve multimodal instruction navigation.

**MINav** is a benchmark for multimodal instruction navigation.

## 🛠️ Installation

Please adhere to the following steps to set up the environment.

1. **Clone the repository**
   ```bash
   git clone https://github.com/felixfjg/NaVLA.git
   cd NaVLA
   ```

2. **Create MINav Benchmark Environment**
   ```bash
   source install_env_bench.sh
   ```

3. **Create NaVLA Environment**
   ```bash
   source install_env_model.sh
   ```

4. **Install Manually**
   
   You can also install the dependencies manually following versions of packages in the provided `requirements.txt` file.

<!-- ...existing code... -->
## 📂 Code Organization

```text
NaVLA/
├── minavbench/                 # MINav benchmark environment and data generation
│   ├── build_datasets/         # Scripts for dataset construction
│   ├── config/                 # Configuration files
│   │   ├── experiments/
│   │   └── tasks/
│   └── third_party/            # Integrated third-party libraries (Habitat, SoundSpaces, etc.)
│       ├── ...                 # (third-party code)
│       └── minav_bench/        # source code of MINav benchmark
├── model/                      # Implementation of the NaVLA^2 model
│   ├── NaVLA/                  # Core model code (LLaVA-based)
│   └── modules.py
├── scripts/                    # scripts for evaluation
├── utils/                      # utility functions
├── assets/                     # static assets
├── eval.py                     # Evaluation entry point
├── eval.sh                     # Evaluation shell script
└── install_env_*.sh            # Environment setup scripts
```

## 🚀 Evaluation

To evaluate NaVLA$^2$ model on MINav benchmark, you can use the provided shell script:

```bash
bash eval.sh
```

## 📝 TODO

- [x] **Code Release**: Code for MINav benchmark and NaVLA model.
- [x] **Data Collection**: Released scripts for MINav data collection (`minavbench/build_datasets`).
- [x] **Evaluation**: Released evaluation scripts.
- [ ] **Reorganization**: Reorganize codebase for better readability and reproducibility, and provide a more detailed README.
- [ ] **Model Weights**: Release pretrained NaVLA checkpoints.
- [ ] **Dataset**: Release the processed MINav dataset.
- [ ] **Training**: Release NaVLA training scripts.

<!-- ## 🔗 Citation

If you find this work useful, please cite our paper:

```bibtex
@article{navla2023,
  title={NaVLA$^2$: A Vision-Language-Audio-Action Model for Multimodal Instruction Navigation},
  author={Your Name and Collaborators},
  journal={arXiv preprint arXiv:2308.00692},
  year={2023}
}
``` -->