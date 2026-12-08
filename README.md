## For grading purposes

Team Serial Number: 1

Member name(s): Ethan Silverthorne

Inspirtation: SOme inspiration was taken from repos NanoGpt (https://github.com/karpathy/nanogpt) and Mingpt (https://github.com/karpathy/mingpt) for the training of the model.

## Summary

Small GPT for Python inline code completion. A local only solution to avoid cloud-based inline code completions for both privacy and latency reasons.

Optimizations will be KV cache (E1), quantization (E2), and speculative decoding (E3). These will be measured against baseline to measure impact on speed, quality, and memory. Quality will be a controlled varaible so as part of this expierement quality must remain the same (or within rounding error) of optimizations.

## How to run

1. Create venv on linux:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Download dataset
```
chmod +x download_data.bash
./download_data.bash
```

3. Train model
```
python train.py # took about 4 hours on my CPU, use TPU or GPU if possible
# if the process fails during training, feel free to use the checkpoints which occainsially save your progress and you can use the --resume flag in order to continue from a checkpoint, instead of losing all progress.
```

4. Test if E0, E1, E2, E3 are working properly (Optional)
```
python tests/test_equivalence.py # E0 (compute whole prefix each step) and E1 (KV cache), E3 (speculative decoding)
python tests/test_quantize.py # E2 (int8, one scale per output row)
```

5. Evaluate + Benchmark the model
```
python evaluate.py
cat results/results.csv # or less
```

