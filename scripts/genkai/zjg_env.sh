# Sourced by the zjg job scripts: paths and environment of the zoengjyutgaai work on Genkai (a separate tree, not the older JyutVoice checkout).
# ZR / PY can be set beforehand to run the same job scripts elsewhere, e.g. on winrex:
#   ZR=~/projects/JyutVoice/tmp/zjg_train PY=$ZR/env/bin/python CUDA_VISIBLE_DEVICES=3 sh $ZR/code/scripts/genkai/zjg_prosody.sh
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$ZR/code
export NLTK_DATA=$ZR/nltk_data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $ZR/code
