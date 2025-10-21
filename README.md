# Agric Image Training

Lightweight image classifier training using MobileNetV3-Small on foldered crops dataset in `data/crops/`.

## Dataset layout

Place images under class subfolders like:

```
/home/sibelephant/agric-image-training/
└── data/
    └── crops/
        ├── banana/
        │   ├── image1.jpg
        │   └── ...
        ├── rice/
        └── ...
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train.py \
  --data-dir /home/sibelephant/agric-image-training/data/crops \
  --out-dir /home/sibelephant/agric-image-training/artifacts \
  --epochs 10 --batch-size 32 --image-size 224
```

Artifacts:
- `artifacts/best_model.pt` – checkpoint with class mapping
- `artifacts/model_ts.pt` – TorchScript model for lightweight inference
- `artifacts/class_to_idx.json` – class index map

Key flags:
- `--no-pretrained` to disable ImageNet init
- `--cpu` to force CPU
- `--val-split 0.2` to change train/val split

## Predict

```bash
python predict.py --checkpoint /home/sibelephant/agric-image-training/artifacts/best_model.pt \
  /path/to/test.jpg /another.jpg
```

Output:
```
/path/to/test.jpg: banana (0.972)
```

## Tips
- If GPU is available, it will be used by default.
- Adjust `--image-size` and `--batch-size` to fit memory.
- Add more epochs or enable data augmentation tweaks in `train.py` for accuracy.
