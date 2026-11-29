## Summary

A GPT-style Python code model built from scratch in PyTorch, with a hand-written inference engine: KV caching, int8 quantization, and speculative decoding

## How to run

1. Create venv
on linux:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

2. Download dataset
chmod +x download_data.bash
./download_data.bash


