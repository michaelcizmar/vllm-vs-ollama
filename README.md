# VLLM vs Ollama Tester for Visual Knowledge Graph Extraction

High-throughput knowledge graph extraction from document images using
Qwen but any model that you like that is on huggingface and Ollama.

## Requirements

- NVIDIA GPU with 8GB+ VRAM (16GB+ recommended for higher concurrency)
- Docker Desktop with NVIDIA Container Toolkit
- HuggingFace account to optionally access non public models
- Windows 11 + WSL2 2.7.0+ (if running on Windows)

## GPU Compatibility Notes

This repo was developed and benchmarked on an RTX 5090 (32GB GDDR7) under
WSL2 2.7.1. The configuration will work on other NVIDIA GPUs with these
caveats:

**Minimum (8GB VRAM — e.g. RTX 3070, 4060)**
Lower `--gpu-memory-utilization` and `--max-num-seqs` to avoid OOM:
```yaml
      - --gpu-memory-utilization
      - "0.85"
      - --max-num-seqs
      - "8"
      - --max-model-len
      - "4096"
```

**Comfortable (16GB VRAM — e.g. RTX 3080, 4080)**
Default config works. Reduce `--max-num-seqs` to 16-32:
```yaml
      - --max-num-seqs
      - "16"
```

**Recommended (24GB+ VRAM — e.g. RTX 3090, 4090, 5090)**
Run the default config as-is. Concurrency ceiling scales with VRAM.

**Blackwell-specific (RTX 5080/5090)**
WSL2 2.7.0+ is required for stable CUDA graph capture. See WSL2
prerequisites in the Setup section. Older WSL2 versions will fall back
to `--enforce-eager` mode at approximately 8x throughput loss.

**Non-Blackwell on WSL2 (Ampere/Ada — RTX 30xx/40xx)**
No WSL2 version requirement. CUDA graphs work on these architectures
under older WSL2 versions. Remove `VLLM_FLASH_ATTN_VERSION=2` from the
compose environment if you hit FlashAttention errors.

## Resulting

Testing Qwen/Qwen3-VL-4B-Instruct, via [test_ner](./tests/test_ner.py) the following 
results were observed.  After this was run, it was observed that Ollama running on
the windows host had a max concurrent requests of 8, but it does not look like that
really mattered as there was marginal improvement between 1 and 4.

| Concurrency  | vLLM tok/s | Ollama tok/s |  Speedup |  vLLM P50 | Ollama P50|
| --  | -- | -- | -- | -- |--|
|1    | 123.3|221.6 |    0.56x|     11.41s |      5.19s|
|4    |     391.3     |    232.4 |    1.68x |    13.46s |     14.85s|
|8    |    439.2      |   230.0    | 1.91x    | 25.22s   |   26.92s|
|16   |     933.6     |    231.3   |  4.04x   |  22.25s   |   61.35s|
|27   |     816.6     |    229.2   |  3.56x   |  42.96s   |   76.41s|


## Contributors

* Michael Cizmar 

## License & Intellectual Property

All code, documentation, and artifacts in this repository are the copyright of [Michael B. Cizmar](https://michaelcizmar.com) and are licensed under [MIT](https://github.com/michaelcizmar/minio-plugin/blob/main/LICENSE)

© Michael B. Cizmar. All rights reserved.