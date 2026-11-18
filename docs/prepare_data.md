# Preparing the datasets

`xvec` does not redistribute images. You download the datasets yourself and place them under one
data root (passed as `--data-root`).

## What you need

| Task | Datasets and splits |
|------|---------------------|
| Reproducing the main table (`evaluate.py`, `visualize.py`) | The test split of the 10 targets. ImageNet and the train splits are not needed. |
| Training theta_ft or theta_ft_star on a target (`train.py`) | The train split of that target |
| Training the explainability vector | ImageNet train |

STL10 is the one exception: `torchvision.datasets.STL10` checks for all files of `stl10_binary`,
including `train_X.bin` and `unlabeled_X.bin`, so extract the whole archive even for evaluation.

Each dataset folder of the GT repository (`yuyay/explainability_vector_gt`) contains a manifest,
`{split}.jsonl`, which lists the samples of that split. Each line gives the image path relative to
the data root (`id`), the class index (`label`), and the image size (`size`), in the same order as
the GT attributions:

```json
{"id": "stanford_cars/cars_test/00001.jpg", "label": 180, "size": [224, 224]}
```

The files must sit at exactly these paths. `xvec.data.load_split` checks this and reports the first
missing file. The scripts download the manifests automatically. In the Hub repository, the manifests
are at `{dataset}/{split}.jsonl`. To read them while you prepare the images, download them into a
local folder, here `gt/`, which gives `gt/{dataset}/{split}.jsonl`:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("yuyay/explainability_vector_gt", repo_type="dataset", revision="v1.0", allow_patterns="*.jsonl", local_dir="gt")'
```

## Directory layout

The layout follows the dataset preparation of the task vectors codebase
([mlfoundations/task_vectors](https://github.com/mlfoundations/task_vectors)).

| Dataset  | Paths under the data root | Source |
|----------|---------------------------|--------|
| ImageNet | `imagenet/train/<wnid>/*.JPEG`, `imagenet/val/<wnid>/*.JPEG` | ILSVRC-2012 |
| Cars     | `stanford_cars/cars_train/*.jpg`, `stanford_cars/cars_test/*.jpg` | Stanford Cars |
| DTD      | `dtd/train/<class>/*.jpg`, `dtd/val/<class>/*.jpg` | DTD r1.0.1 (task vectors split) |
| EuroSAT  | `EuroSAT_splits/{train,test}/<class>/*.jpg` | EuroSAT RGB (task vectors split) |
| GTSRB    | `gtsrb/GTSRB/Training/<class>/*.ppm`, `gtsrb/GTSRB/Final_Test/Images/*.ppm` | GTSRB |
| RESISC45 | `resisc45/NWPU-RESISC45/<class>/*.jpg` | NWPU-RESISC45 (manual download) |
| SUN397   | `sun397/{train,val}/<class>/*.jpg` | SUN397 (task vectors split) |
| MNIST    | `MNIST/raw/*` | `torchvision.datasets.MNIST` |
| SVHN     | `svhn/{train,test}_32x32.mat` | `torchvision.datasets.SVHN` |
| CIFAR100 | `cifar-100-python/{train,test,meta}` | `torchvision.datasets.CIFAR100` |
| STL10    | `stl10/stl10_binary/*` | `torchvision.datasets.STL10` |

Labels come from the manifests, so class folder names only need to match the listed paths.

## Datasets with a task vectors split

DTD, EuroSAT, and SUN397 do not ship with the train/test split we used. The manifests define it: copy
each listed file from the original archive to its path under the data root. The file names are those
of the original archives. Only the folders differ:

| Dataset  | Original archive | Path under the data root |
|----------|------------------|--------------------------|
| DTD      | `dtd/images/<class>/<file>.jpg` | `dtd/{train,val}/<class>/<file>.jpg` (`val` is the test split) |
| EuroSAT  | `EuroSAT_RGB/<class>/<file>.jpg` (`2750/<class>/` in older archives) | `EuroSAT_splits/{train,test}/<class>/<file>.jpg` |
| SUN397   | `SUN397/<letter>/<class>/.../<file>.jpg` | `sun397/{train,val}/<letter>_<class>_.../<file>.jpg` (`val` is the test split) |

For SUN397, the class folder is the original category path with `/` replaced by `_`, for example
`/a/abbey` becomes `a_abbey` and `/b/bakery/shop` becomes `b_bakery_shop`.

## Letterbox resizing

The original experiments pre-resized the images of **ImageNet, Cars, DTD, GTSRB, and SUN397** to
224x224. Each image was fit inside 224x224 and padded with black (letterbox). The other datasets are
used at their original resolution. To reproduce the preprocessing, run the following on every image
of these five datasets, writing the output to the same relative path:

```bash
convert "$SRC" -resize 224x224 -gravity center -background black -extent 224x224 "$DST"
```

This is ImageMagick's `convert`. `load_split` warns when an image size differs from the size
recorded in the manifest.
