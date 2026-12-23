# Seg2Click: Learning Pixel-Level Action Masks for GUI Visual Grounding

<p align="center">📄 <a href="https://arxiv.org/abs/2610.16234">Paper</a> &nbsp;|&nbsp; 🤗 <a href="#model-zoo">Models</a> &nbsp;|&nbsp; 💽 <a href="#data">Data</a> &nbsp;|&nbsp; 🖱️ <a href="https://huggingface.co/spaces/jcwang0602/Seg2Click">Live demo</a></p>

<p align="center"><img src="assets/teaser.png" width="96%"></p>

Seg2Click predicts an executable pixel region for a GUI instruction and extracts a click with a deterministic rule. The figure compares grounding accuracy and inference latency for matched output representations.

## Method

<p align="center"><img src="assets/framework.png" width="96%"></p>

The model fuses visual-token features with language-model image states, conditions the fused map on an action query, and predicts a dense action mask with a pixel-shuffle decoder. Box annotations provide binary mask supervision with a BCE and Dice objective. At inference, the mask is thresholded, its largest 4-connected component is selected, and the click is placed at the component's distance-transform maximum.

<a id="model-zoo"></a>

## Model Zoo

Hit@1 (%) on ScreenSpot, ScreenSpot-v2 and ScreenSpot-Pro:

| Model | Backbone | ScreenSpot | ScreenSpot-v2 | ScreenSpot-Pro |
|---|---|---:|---:|---:|
| [Seg2Click](https://huggingface.co/jcwang0602/Seg2Click-Qwen2-VL-2B) | Qwen2-VL-2B | 85.8 | 88.1 | 40.1 |
| [Seg2Click](https://huggingface.co/jcwang0602/Seg2Click-Qwen2.5-VL-3B) | Qwen2.5-VL-3B | 89.5 | 91.7 | 47.2 |
| [Seg2Click](https://huggingface.co/jcwang0602/Seg2Click-Qwen3-VL-2B) | Qwen3-VL-2B | 89.7 | 92.4 | 44.9 |
| [Seg2Click](https://huggingface.co/jcwang0602/Seg2Click-Qwen3.5-0.8B) | Qwen3.5-0.8B | 90.3 | 92.0 | 48.1 |
| [Seg2Click](https://huggingface.co/jcwang0602/Seg2Click-Qwen3.5-2B) | Qwen3.5-2B | 90.6 | 92.8 | 55.7 |
| [Seg2Click](https://huggingface.co/jcwang0602/Seg2Click-Qwen3.5-4B) | Qwen3.5-4B | 93.1 | 94.9 | 59.0 |
| [Seg2Click](https://huggingface.co/jcwang0602/Seg2Click-Qwen3.5-9B) | Qwen3.5-9B | 92.9 | 94.7 | **67.0** |

### Matched output representations

All methods use the Qwen3.5-0.8B backbone and the same evaluation protocol. The first three columns are open-loop Hit@1 (%); MiniWoB++ columns are closed-loop task success and interactive precision (%).

| Representation | ScreenSpot | ScreenSpot-v2 | ScreenSpot-Pro | MiniWoB++ success | Interactive precision |
|---|---:|---:|---:|---:|---:|
| Coordinate generation | 85.2 | 88.8 | 44.6 | 42.0 | 32.1 |
| GUI-Actor | 84.1 | 86.1 | 37.8 | 72.5 | 71.8 |
| GUI-Actor + Verifier | 86.3 | 88.3 | 42.1 | 76.5 | 76.8 |
| **Seg2Click** | **90.3** | **92.0** | **48.1** | **80.0** | **88.4** |

## Install

```bash
git clone https://github.com/jcwang0602/Seg2Click.git
cd Seg2Click
conda create -n seg2click python=3.10 -y
conda activate seg2click
# Install PyTorch compatible with your CUDA driver, then:
pip install -e .
# Qwen2.5-VL training requires FlashAttention 2; Qwen3.5 can use optional kernels.
pip install flash-attn --no-build-isolation
pip install -e ".[qwen35-kernels]"
```

## Data

Training uses the processed GUI-Actor grounding dataset (1,255,208 records) described in [`data/data_config.yaml`](data/data_config.yaml). Place source annotations and images under `data/GUI-Actor-Data/`, then prepare the indexed JSONL files:

```bash
python scripts/prepare_training_data.py
python scripts/prepare_training_data.py --check-only
```

Evaluation datasets go under `data/eval/`: ScreenSpot, ScreenSpot-v2 and ScreenSpot-Pro. Place base model snapshots under `checkpoints/` or set `BASE_MODEL` when launching a recipe.

## Training

Training entry points are organized by backbone under `training/`; reproducible launch recipes are in `scripts/train/`. Each recipe trains one epoch with the unified data config, cosine schedule, BF16 and TF32. The default effective batch is 32 across eight GPUs. Qwen2, Qwen2.5 and Qwen3 use rank-16 LoRA; reported Qwen3.5 recipes use rank-2 LoRA.

```bash
bash scripts/train/qwen2vl_seg2click.sh
MODEL_SIZE=3b bash scripts/train/qwen25vl_seg2click.sh
bash scripts/train/qwen3vl_seg2click.sh
bash scripts/train/qwen35_seg2click.sh
MODEL_SIZE=9b bash scripts/train/qwen35_seg2click.sh
```

Set `NUM_GPUS`, `BATCH_SIZE`, `GRAD_ACCUM`, `BASE_MODEL`, `OUTPUT_DIR` and `LR` to override defaults. Outputs default under `experiments/`; use `RESUME_FROM_CHECKPOINT` to resume.

## Evaluation

The launchers start three independent processes in parallel, one per benchmark. Set three visible GPU IDs:

```bash
CHECKPOINT=experiments/seg2click_qwen35_0.8b_seg2click_c1024 GPUS=0,1,2 \
  bash scripts/eval/evaluate_seg2click.sh
```

For a single benchmark, invoke `eval/evaluate_seg2click.py` directly with `--benchmark screenspot`, `screenspot_v2` or `screenspot_pro`.

## Repository layout

```text
seg2click/             Model and inference library
training/              Backbone-specific training entry points
scripts/train/         Reproducible training recipes
scripts/eval/          Per-benchmark parallel evaluation launchers
eval/                  Benchmark data, decoding and evaluators
data/data_config.yaml  Unified training data configuration
tests/                 CPU unit tests
```

## Citation

```bibtex
@article{seg2click2026,
  title   = {Seg2Click: Learning Pixel-Level Action Masks for GUI Visual Grounding},
  author  = {Wang, Jingchao and Huang, Dingjiang},
  journal = {arXiv preprint arXiv:2610.16234},
  year    = {2026},
  doi     = {10.48550/arXiv.2610.16234},
  url     = {https://arxiv.org/abs/2610.16234}
}
```

## License

The Seg2Click source code and released Seg2Click checkpoints are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Attribution is required and commercial use is not permitted.
Third-party components and base model weights retain their upstream license terms.
