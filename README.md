# MedSAM pipeline v.1.0

## Usage

```shell
# training
uv run main.py --config=config.file.name.json

# inference example

```shell
# with random sampling
uv run predict.py --config=config.dev.json --path="/Users/piotrswiecik/dev/ives/coronary/datasets/arcade/syntax/test/images" --model="/Users/piotrswiecik/dev/ives/coronary/medsam_pipeline/data/model/best_model_focal_augment.pth" --samples=10

uv run predict.py --config=config.dev.json --path="/Users/piotrswiecik/dev/ives/coronary/datasets/wum_v2" --model="/Users/piotrswiecik/dev/ives/coronary/medsam_pipeline/data/model/best_model_focal_augment.pth" --samples=10

# with selected samples
uv run predict.py --config=config.dev.json --path="/Users/piotrswiecik/dev/ives/coronary/datasets/arcade/syntax/test/images" --model="/Users/piotrswiecik/dev/ives/coronary/medsam_pipeline/data/model/best_model_focal_augment.pth" --samples="1,2,3"

uv run predict.py --config=config.dev.json --path="/Users/piotrswiecik/dev/ives/coronary/datasets/wum_v2" --model="/Users/piotrswiecik/dev/ives/coronary/medsam_pipeline/data/model/best_model_focal_augment.pth" --samples="1,2,3"
```

## clahe testing

```shell
uv run preprocessing.py /Users/piotrswiecik/dev/ives/coronary/datasets/wum_v2/43_I0508338.VIM.DCM.18.png
```

## aug pipeline testing

```shell
MPLBACKEND=Agg uv run python visualize_augmentations.py --num-samples 1 --save-dir tmp_vis --no-show
```
