# Explainability Vector

Official implementation of **"Transferring Visual Explainability from Self-Explaining to Prediction-Only
Vision Transformers via Task Arithmetic"** (NeurIPS 2026).

Paper (preprint): https://arxiv.org/abs/2507.04380

A self-explaining CLIP ViT outputs class logits and patch-level attributions in one forward pass: it applies
the zero-shot classification head to the projected patch tokens as well as to the image token. The
*explainability vector* is the parameter difference between a self-explaining model trained with patch-level
explanation supervision and a prediction-only model trained on the same data:

```
tau_star = theta_ft_star(ImageNet+X) - theta_ft(ImageNet)
```

Adding it to a prediction-only classifier gives that classifier explanation capability without any
target-side explanation labels:

```
theta = theta_base + lambda_1 * (theta_ft(target) - theta_base) + lambda_2 * tau_star      # lambda_1 = 1.0, lambda_2 = 0.7
```

## Installation

To reproduce the paper, install the exact versions we used:

```bash
pip install -r requirements.txt
pip install -e .
```

To add the package to an existing environment, run only `pip install -e .`. It accepts compatible versions
(for example PyTorch 2.x) and keeps the ones you already have. The results were reproduced with Python 3.10,
PyTorch 2.6.0, and open_clip_torch 3.2.0.

## Quickstart: add explainability to your classifier

**Supported models.** The vector applies to CLIP ViT-B/32 image encoders that were finetuned from the
OpenAI weights with a *frozen zero-shot head*, as in the task vectors recipe. Classifiers with a trained
linear head are not supported.

```python
import torch
from PIL import Image
from xvec import (apply_explainability_vector, build_zeroshot_head, load_base,
                  load_encoder_state, predict_and_explain)
from xvec.hub import resolve

clip, preprocess = load_base()                                            # OpenAI CLIP ViT-B/32
state = load_encoder_state("my_finetuned_encoder.pt")                     # your finetuned image encoder
clip.visual.load_state_dict({k[len("visual."):]: v for k, v in state.items()})

vector = load_encoder_state(resolve("yuyay/explainability_vector", "vectors/ViT-B-32/imagenet.safetensors"))
apply_explainability_vector(clip.visual, vector, lam=0.7)

head = build_zeroshot_head(clip, ["cat", "dog", "bird"])                  # or pass templates, e.g. open_clip.OPENAI_IMAGENET_TEMPLATES
images = preprocess(Image.open("assets/cat.jpg").convert("RGB"))[None]
with torch.no_grad():
    logits, attrs = predict_and_explain(clip.visual, head, images)        # [1, 3], [1, 49, 3]
```

`attrs[:, :, c]` is the 7x7 patch attribution map (row-major) for class `c`. `load_encoder_state` accepts
open_clip state dicts (`visual.*` or bare vision-tower keys) and task vectors `ImageEncoder` state dicts
(`model.visual.*`). A checkpoint that pickles the whole module, as `torch.save(model)` in task vectors does,
needs `load_encoder_state(path, trust_pickle=True)`. Only use it for files you trust.

The same in one command:

```bash
python scripts/demo.py --image assets/cat.jpg --classnames "cat,dog,bird" [--checkpoint my_finetuned_encoder.pt] --out out.png
```

Without `--checkpoint`, the vector is added to the zero-shot OpenAI CLIP ViT-B/32 and the command writes the
figure below. The right panel highlights the 10 patches with the highest attribution for the predicted class.

<p align="center"><img src="assets/demo_cat.png" width="560" alt="Input image and the top-10 patches of the predicted class"></p>

**Choosing lambda_2.** Larger values strengthen the transferred explanations and lower accuracy. The paper
uses 0.7. See the appendix of the paper for selecting lambda_2 without target-side explanation labels.

**Note on the architecture.** The model is created with `open_clip.create_model_and_transforms("ViT-B-32",
pretrained="openai")`, which uses standard GELU. open_clip warns that the OpenAI weights were trained with
QuickGELU. All released checkpoints were trained and evaluated with this exact configuration, so keep it.

## Released files

| Hub repository | Content |
|---|---|
| [`yuyay/explainability_vector`](https://huggingface.co/yuyay/explainability_vector) (model) | `vectors/ViT-B-32/imagenet.safetensors` (the explainability vector) and `imagenet.json`; `checkpoints/ViT-B-32/{dataset}/finetuned.safetensors` (theta_ft) and `finetuned_star.safetensors` (theta_ft_star, alpha = 0.8) for ImageNet and the 10 targets; `heads/ViT-B-32/{dataset}.safetensors` and `{dataset}.json` (zero-shot heads and class names) |
| [`yuyay/explainability_vector_gt`](https://huggingface.co/datasets/yuyay/explainability_vector_gt) (dataset) | `{dataset}/{train,test}.safetensors` (7x7 GT patch attributions and labels), `{dataset}/{train,test}.jsonl` (ordered sample list), `{dataset}/meta.json` |

Only vision-tower weights are stored. The base model theta_base is downloaded by open_clip. Every script takes
`--model-source` and `--gt-source`, which accept a Hub repo id or a local directory with the same layout.
The official repositories are read at the tag `v1.0`, the files used for the results in this README. To use
another revision, append it to the repo id, e.g. `--model-source yuyay/explainability_vector@main`.

## Reproducing the paper

1. Prepare the datasets as described in [docs/prepare_data.md](docs/prepare_data.md).
2. Evaluate the six models of the main table on the 10 targets. Targets can be split across GPUs.

   ```bash
   CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --data-root /path/to/data --targets Cars,DTD,EuroSAT,GTSRB,RESISC45 --out outputs/eval.jsonl
   CUDA_VISIBLE_DEVICES=1 python scripts/evaluate.py --data-root /path/to/data --targets SUN397,SVHN,MNIST,CIFAR100,STL10 --out outputs/eval.jsonl
   ```

   All 60 (target, method) pairs take about 36 minutes on three NVIDIA RTX 6000 Ada GPUs. `evaluate.py`
   appends to `--out`. If you run a pair again, `summarize.py` keeps its last line.

3. Build the table (markdown and LaTeX). Bold and underline follow the paper: best among the proposed method
   and the baselines, and no significant difference from the best by a paired t-test (p >= 0.05).

   ```bash
   python scripts/summarize.py outputs/eval.jsonl
   ```

   The expected result is below: the mean (std) over the 10 targets. On other hardware, values can differ
   by about 0.001.

   | Model | Accuracy | E-RMSE (lower is better) | Rank corr. | IoU@1 | IoU@5 | IoU@10 |
   |---|---|---|---|---|---|---|
   | Zero-shot (theta_base) | 0.475 (0.211) | 1.508 (0.069) | -0.095 (0.059) | 0.012 (0.006) | 0.040 (0.013) | 0.090 (0.021) |
   | Finetuned on ImageNet (theta_ft, source) | 0.379 (0.239) | 1.528 (0.081) | -0.128 (0.076) | 0.009 (0.006) | 0.031 (0.016) | 0.074 (0.026) |
   | Finetuned on ImageNet+X (theta_ft_star, source) | 0.353 (0.243) | 1.149 (0.092) | 0.197 (0.063) | 0.106 (0.059) | 0.187 (0.082) | 0.261 (0.079) |
   | Finetuned on target (theta_ft) | 0.890 (0.106) | 1.562 (0.084) | -0.145 (0.068) | 0.009 (0.005) | 0.033 (0.013) | 0.076 (0.021) |
   | **Proposed** (theta_ft + 0.7 tau_star) | 0.886 (0.113) | 1.125 (0.116) | 0.200 (0.061) | 0.133 (0.092) | 0.216 (0.114) | 0.279 (0.093) |
   | Finetuned on target+X (theta_ft_star, oracle) | 0.909 (0.100) | 1.028 (0.224) | 0.242 (0.104) | 0.248 (0.217) | 0.291 (0.189) | 0.328 (0.140) |

   The oracle uses GT attributions of the target dataset for training and is shown as a reference. See the
   paper for the per-dataset results.

4. Draw the qualitative figure (top-10 patches).

   ```bash
   python scripts/visualize.py --data-root /path/to/data --out-dir outputs/figures
   ```

## Training

`scripts/train.py` finetunes the image encoder with the head frozen. The loss is
`(1 - alpha) * MSE(attr[y], standardized GT) + alpha * CE`. With `--alpha 1.0`, the GT is not used.

```bash
# theta_ft: prediction-only classifier, from the OpenAI weights
python scripts/train.py --dataset ImageNet --init zeroshot --alpha 1.0 --epochs 4 --data-root /path/to/data --out imagenet_ft.safetensors
# theta_ft_star: self-explaining model, from theta_ft
python scripts/train.py --dataset ImageNet --init imagenet_ft.safetensors --alpha 0.8 --epochs 4 --data-root /path/to/data --out imagenet_ft_star.safetensors
```

Then `tau_star = theta_ft_star - theta_ft` (`xvec.task_vector(ft, ft_star)`). The common settings are AdamW,
lr 1e-5, weight decay 0.1, 500 warmup steps with cosine decay, batch size 128, and gradient clipping at 1.0.
The epochs used for the released checkpoints are:

| Dataset | ImageNet | Cars | DTD | EuroSAT | GTSRB | MNIST | RESISC45 | SUN397 | SVHN | CIFAR100 | STL10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| theta_ft (`--init zeroshot --alpha 1.0`) | 4 | 35 | 76 | 12 | 11 | 5 | 15 | 14 | 4 | 8 | 5 |
| theta_ft_star (`--init <theta_ft> --alpha 0.8`) | 4 | 20 | 40 | 12 | 11 | 5 | 15 | 14 | 4 | 5 | 5 |

**Example: train on a target and evaluate.** The commands below train theta_ft and theta_ft_star on STL10
and evaluate them with the released explainability vector. `evaluate.py` reads every file from
`--model-source`, so put your checkpoints in a local directory with the release layout, next to the
released vector and head.

```bash
# 1. Train theta_ft and theta_ft_star
python scripts/train.py --dataset STL10 --init zeroshot --alpha 1.0 --epochs 5 --data-root /path/to/data --out stl10_ft.safetensors
python scripts/train.py --dataset STL10 --init stl10_ft.safetensors --alpha 0.8 --epochs 5 --data-root /path/to/data --out stl10_ft_star.safetensors

# 2. Build a local model source: the released vector and head, and your checkpoints
python -c 'from huggingface_hub import snapshot_download; snapshot_download("yuyay/explainability_vector", revision="v1.0", allow_patterns=["vectors/*", "heads/ViT-B-32/STL10.*"], local_dir="my_models")'
mkdir -p my_models/checkpoints/ViT-B-32/STL10
cp stl10_ft.safetensors my_models/checkpoints/ViT-B-32/STL10/finetuned.safetensors
cp stl10_ft_star.safetensors my_models/checkpoints/ViT-B-32/STL10/finetuned_star.safetensors

# 3. Evaluate theta_ft, the proposed method (theta_ft + 0.7 tau_star), and theta_ft_star
python scripts/evaluate.py --data-root /path/to/data --model-source my_models --targets STL10 --methods tgt_ft,proposed,oracle --out outputs/eval_stl10.jsonl
```

To compare with the released checkpoints, run step 3 without `--model-source`. Retrained checkpoints do not
match the released ones bit for bit, so the metrics differ slightly.

## License

Copyright (c) 2026 Yuya Yoshikawa, Ryotaro Shimizu, Takahiro Kawashima, Yuki Saito

| Release | License |
|---|---|
| Code (this repository) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Model weights and the explainability vector (`yuyay/explainability_vector`) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| GT attributions (`yuyay/explainability_vector_gt`) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Example images (`assets/cat.jpg`, `assets/demo_cat.png`) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

The GT attributions are derived from the source datasets, whose terms of use also apply to the images you
download. ImageNet and some other datasets are restricted to non-commercial research use.

## Acknowledgments

The dataset layout and the checkpoint format follow the task vectors codebase
([mlfoundations/task_vectors](https://github.com/mlfoundations/task_vectors)). The model, the zero-shot
templates, and the learning-rate schedule come from [OpenCLIP](https://github.com/mlfoundations/open_clip).

## Citation

```bibtex
@inproceedings{yoshikawa2026explainability,
  title     = {Transferring Visual Explainability from Self-Explaining to Prediction-Only Vision Transformers via Task Arithmetic},
  author    = {Yoshikawa, Yuya and Shimizu, Ryotaro and Kawashima, Takahiro and Saito, Yuki},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
