## Summary

A GPT-style Python code model built from scratch in PyTorch, with a hand-written inference engine: KV caching, int8 quantization, and speculative decoding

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

