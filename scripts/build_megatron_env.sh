#!/usr/bin/env bash
# Legacy environment recipe. For the SimReg demo, follow the root README.
# This recipe uses FlashAttention 2. Set USE_FLASH_ATTN=0 for SimReg.
# Install Anaconda3
wget https://repo.anaconda.com/archive/Anaconda3-2024.02-1-Linux-x86_64.sh

bash Anaconda3-2024.02-1-Linux-x86_64.sh -b
source ~/.bashrc
"$HOME/anaconda3/bin/conda" init
source ~/.bashrc
conda config --set auto_activate_base false
source ~/.bashrc

rm -rf Anaconda3-2024.02-1-Linux-x86_64.sh

# Create Env
conda remove -n Megatron-LM --all -y
conda create -n Megatron-LM python=3.10 \
    cuda-toolkit=12.8 \
    cuda-nvcc=12.8 \
    cuda-cupti=12.8 \
    cudnn=9.8.0.87=cuda12.8 \
    gcc_linux-64 \
    gxx_linux-64 \
    -c nvidia -c conda-forge -y

source ~/.bashrc
conda activate Megatron-LM

# Export Env variable
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++

# NVTX include for TransformerEngine
mkdir -p $CONDA_PREFIX/include
git clone https://github.com/NVIDIA/NVTX.git
cp -r NVTX/c/include/nvtx3 $CONDA_PREFIX/include/
rm -rf NVTX

# Install python base package
pip install protobuf transformers pandas sentencepiece tqdm nltk einops cython tensorboardX safetensors

pip install pybind11 six ftfy langdetect boto3 regex bs4 newspaper3k htmlmin tldextract tensorboard py-cpuinfo packaging==22

pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128

pip install flash-attn==2.7.4.post1

# Install apex for TransformerEngine
# Install apex
git clone https://github.com/NVIDIA/apex
pip uninstall apex -y
cd apex
sed -i '/check_cuda_torch_binary_vs_bare_metal(CUDA_HOME)/s/^/# /' setup.py
NVCC_APPEND_FLAGS="--threads 4" pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation --config-settings "--build-option=--cpp_ext --cuda_ext --parallel 8" ./
cd ..
rm -rf apex

pip install 'packaging<24' 'setuptools<68' --upgrade

# Install TransformerEngine
pip uninstall transformer-engine -y
git clone --branch stable --recursive https://github.com/NVIDIA/TransformerEngine.git
cd TransformerEngine
export NVTE_FRAMEWORK=pytorch
pip3 install .
cd ..
rm -rf TransformerEngine
