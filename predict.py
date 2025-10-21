#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


def build_transform(image_size: int) -> transforms.Compose:
	return transforms.Compose([
		transforms.Resize(int(image_size * 1.15)),
		transforms.CenterCrop(image_size),
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	])


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
	ckpt = torch.load(checkpoint_path, map_location=device)
	num_classes = ckpt.get("num_classes")
	image_size = ckpt.get("image_size", 224)
	model = models.mobilenet_v3_small(weights=None)
	in_features = model.classifier[-1].in_features
	model.classifier[-1] = nn.Linear(in_features, num_classes)
	model.load_state_dict(ckpt["model_state"])
	model.eval().to(device)
	return model, image_size, ckpt["class_to_idx"]


def predict(model: nn.Module, image_paths: List[str], device: torch.device, image_size: int, class_to_idx: dict) -> None:
	idx_to_class = {v: k for k, v in class_to_idx.items()}
	tfm = build_transform(image_size)
	for p in image_paths:
		img = Image.open(p).convert("RGB")
		x = tfm(img).unsqueeze(0).to(device)
		with torch.no_grad():
			logits = model(x)
			probs = torch.softmax(logits, dim=1)[0]
			pred_idx = int(torch.argmax(probs).item())
			pred_class = idx_to_class[pred_idx]
			pred_prob = float(probs[pred_idx].item())
		print(f"{p}: {pred_class} ({pred_prob:.3f})")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Predict image classes with a trained MobileNetV3 model")
	parser.add_argument("--checkpoint", type=str, default=str(Path("artifacts") / "best_model.pt"))
	parser.add_argument("images", nargs="+", help="Image file paths to classify")
	parser.add_argument("--cpu", action="store_true", help="Force CPU")
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
	model, image_size, class_to_idx = load_model(args.checkpoint, device)
	predict(model, args.images, device, image_size, class_to_idx)
