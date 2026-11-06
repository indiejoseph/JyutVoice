# Sourced by the zjg job scripts: paths and environment of the zoengjyutgaai work on Genkai (a separate tree, not the older JyutVoice checkout).
export ZR=$HOME/jc/projects/jyutvoice-zjg
export PY=$ZR/venv/bin/python
export PYTHONPATH=$ZR/code
export NLTK_DATA=$ZR/nltk_data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd $ZR/code
