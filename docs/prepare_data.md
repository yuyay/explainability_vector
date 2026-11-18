# Preparing the datasets

`xvec` does not redistribute images. You download the datasets yourself and place them under one
data root (passed as `--data-root`).

Each dataset folder of the GT repository (`yuyay/explainability_vector_gt`) contains a manifest,
`{split}.jsonl`, which lists the samples of that split. Each line gives the image path relative to
the data root (`id`), the class index (`label`), and the image size (`size`), in the same order as
the GT attributions:

```json
{"id": "stanford_cars/cars_test/00001.jpg", "label": 180, "size": [224, 224]}
```

The files must sit at exactly these paths. `xvec.data.load_split` checks this and reports the first
missing file. The scripts download the manifests automatically. To read them while you prepare the
images, download them into `gt/`:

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
