@echo off
REM ============================================================================
REM  VideoPhy-2 AutoEval — Windows Environment Setup
REM  Prerequisites: Anaconda/Miniconda, NVIDIA GPU with CUDA, git-lfs
REM ============================================================================

echo [1/5] Creating conda environment (Python 3.10)...
call conda create -n videophy python=3.10 -y
call conda activate videophy

echo.
echo [2/5] Installing PyTorch (CUDA 12.1)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo [3/5] Installing core dependencies...
pip install transformers==4.28.1 peft==0.4.0 accelerate==0.20.3
pip install einops sentencepiece opencv-python decord
pip install pandas tqdm numpy scipy
pip install icecream ruamel.yaml sconf tensorboardX tensorboard h5py
pip install flask fastapi uvicorn markdown2 gradio chardet cchardet

echo.
echo [4/5] Verifying GPU...
python -c "import torch; assert torch.cuda.is_available(), 'CUDA NOT AVAILABLE!'; print(f'GPU: {torch.cuda.get_device_name(0)}')"

echo.
echo [5/5] Downloading VideoPhy-2-AutoEval model (~14GB)...
git lfs install
if not exist "videophy_2_auto" (
    git clone https://huggingface.co/videophysics/videophy_2_auto
) else (
    echo Model already downloaded at .\videophy_2_auto
)

echo.
echo ============================================================================
echo  Setup complete! Run evaluation:
echo    conda activate videophy
echo    cd VIDEOPHY2
echo    python eval_runner.py --input examples/sa_pc.csv --checkpoint ../videophy_2_auto --output output --all
echo ============================================================================
