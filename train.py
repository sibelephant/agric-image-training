#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
	train_tfm = transforms.Compose([
		transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
		transforms.RandomHorizontalFlip(),
		transforms.RandomVerticalFlip(p=0.1),
		transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	])
	eval_tfm = transforms.Compose([
		transforms.Resize(int(image_size * 1.15)),
		transforms.CenterCrop(image_size),
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	])
	return train_tfm, eval_tfm


def create_dataloaders(data_dir: str, image_size: int, batch_size: int, num_workers: int, val_split: float) -> Tuple[DataLoader, DataLoader, dict]:
	train_tfm, eval_tfm = build_transforms(image_size)
	full_ds = datasets.ImageFolder(root=data_dir, transform=train_tfm)
	class_to_idx = full_ds.class_to_idx

	# simple split
	num_items = len(full_ds)
	val_len = int(num_items * val_split)
	train_len = num_items - val_len
	train_ds, val_ds = torch.utils.data.random_split(full_ds, [train_len, val_len])
	# evaluation transform for val
	val_ds.dataset.transform = eval_tfm

	train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
	val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
	return train_loader, val_loader, class_to_idx


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
	model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
	# replace classifier
	in_features = model.classifier[-1].in_features
	model.classifier[-1] = nn.Linear(in_features, num_classes)
	return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
	model.eval()
	correct = 0
	total = 0
	loss_sum = 0.0
	criterion = nn.CrossEntropyLoss()
	with torch.no_grad():
		for images, targets in loader:
			images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
			outputs = model(images)
			loss = criterion(outputs, targets)
			loss_sum += loss.item() * images.size(0)
			preds = outputs.argmax(dim=1)
			correct += (preds == targets).sum().item()
			total += images.size(0)
	avg_loss = loss_sum / max(1, total)
	acc = correct / max(1, total)
	return avg_loss, acc


def train(args: argparse.Namespace) -> None:
	device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
	print(f"Using device: {device}")

	train_loader, val_loader, class_to_idx = create_dataloaders(
		data_dir=args.data_dir,
		image_size=args.image_size,
		batch_size=args.batch_size,
		num_workers=args.workers,
		val_split=args.val_split,
	)

	model = build_model(num_classes=len(class_to_idx), pretrained=not args.no_pretrained)
	model.to(device)

	criterion = nn.CrossEntropyLoss()
	optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

	best_acc = 0.0
	os.makedirs(args.out_dir, exist_ok=True)
	class_map_path = Path(args.out_dir) / "class_to_idx.json"
	with open(class_map_path, "w") as f:
		json.dump(class_to_idx, f, indent=2)

	for epoch in range(1, args.epochs + 1):
		model.train()
		total = 0
		loss_sum = 0.0
		for images, targets in train_loader:
			images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
			optimizer.zero_grad(set_to_none=True)
			outputs = model(images)
			loss = criterion(outputs, targets)
			loss.backward()
			optimizer.step()
			loss_sum += loss.item() * images.size(0)
			total += images.size(0)

		train_loss = loss_sum / max(1, total)
		val_loss, val_acc = evaluate(model, val_loader, device)
		scheduler.step()

		print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

		# Save best
		if val_acc >= best_acc:
			best_acc = val_acc
			best_path = Path(args.out_dir) / "best_model.pt"
			torch.save({
				"model_state": model.state_dict(),
				"num_classes": len(class_to_idx),
				"class_to_idx": class_to_idx,
				"image_size": args.image_size,
			}, best_path)

	# Export simple TorchScript for lightweight inference
	model.eval()
	dummy = torch.randn(1, 3, args.image_size, args.image_size, device=device)
	traced = torch.jit.trace(model, dummy)
	tsj_path = Path(args.out_dir) / "model_ts.pt"
	traced.save(str(tsj_path))
	print(f"Saved TorchScript model to {tsj_path}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train a lightweight MobileNetV3 classifier on foldered images")
	parser.add_argument("--data-dir", type=str, default=str(Path("data") / "crops"), help="Root folder with class subfolders")
	parser.add_argument("--out-dir", type=str, default="artifacts", help="Directory to store models and metadata")
	parser.add_argument("--image-size", type=int, default=224, help="Input image size")
	parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
	parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
	parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
	parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
	parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
	parser.add_argument("--val-split", type=float, default=0.2, help="Validation split fraction")
	parser.add_argument("--no-pretrained", action="store_true", help="Do not use ImageNet pretrained weights")
	parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	train(args)
