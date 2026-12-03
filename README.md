# CUDA Image Pipeline

Batch GPU pipeline: RGB -> grayscale (custom kernel) -> 5x5 Gaussian blur (custom kernel) -> Sobel edges (custom kernel). Processes a whole folder in one run and optionally compares against a CPU version.

## Requirements
CUDA toolkit with NPP, `curl`.

## Run
```
./run.sh
```
Or manually:
```
./scripts/get_data.sh 200
make
./pipeline --input_dir data --output_dir output --benchmark
```

## Flags
- `--input_dir DIR` input images (jpg/png/bmp)
- `--output_dir DIR` where `*_edges.png` are written
- `--max_images N` limit count
- `--benchmark` also time the CPU version

Log of a run is in `logs/execution_log.txt`.

## Notes
GPU time includes host<->device copies and per-image allocation.
