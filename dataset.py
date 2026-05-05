import os
import json
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def find_image_files(root_dir, recursive_within_class=False):
    image_files = []
    for f in os.listdir(root_dir):
        ext = os.path.splitext(f)[1].lower()
        if ext in SUPPORTED_EXTS:
            image_files.append(os.path.join(root_dir, f))
        elif recursive_within_class and os.path.isdir(os.path.join(root_dir, f)):
            sub_dir = os.path.join(root_dir, f)
            for sf in os.listdir(sub_dir):
                ext_s = os.path.splitext(sf)[1].lower()
                if ext_s in SUPPORTED_EXTS:
                    image_files.append(os.path.join(sub_dir, sf))
    return sorted(image_files)


def scan_dataset(data_root):
    classes = sorted([
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and
        len(find_image_files(os.path.join(data_root, d))) > 0
    ])
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    samples = []
    for cls_name in classes:
        cls_dir = os.path.join(data_root, cls_name)
        files = find_image_files(cls_dir)
        idx = class_to_idx[cls_name]
        for f in files:
            samples.append((f, idx))

    return samples, class_to_idx


class GANImageDataset(Dataset):
    def __init__(self, data_root, transform=None):
        self.data_root = data_root
        self.transform = transform
        self.samples, self.class_to_idx = scan_dataset(data_root)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found in {data_root}. "
                f"Ensure subdirectories contain images with extensions: {SUPPORTED_EXTS}"
            )

        print(f"Dataset: {len(self.samples)} images, {len(self.class_to_idx)} classes")
        for cls_name, idx in sorted(self.class_to_idx.items(), key=lambda x: x[1]):
            count = sum(1 for _, c in self.samples if c == idx)
            print(f"  [{idx}] {cls_name}: {count} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, label = self.samples[index]
        img = Image.open(img_path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def save_class_mapping(self, path):
        with open(path, 'w') as f:
            json.dump(self.class_to_idx, f, indent=2)

    @staticmethod
    def load_class_mapping(path):
        with open(path, 'r') as f:
            return json.load(f)


def get_transforms(split='train', resolution=128):
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])


def get_data_loaders(data_root, batch_size=32, resolution=128, val_ratio=0.2, num_workers=4, seed=1000):
    full_dataset = GANImageDataset(data_root, transform=None)

    train_transform = get_transforms('train', resolution)
    val_transform = get_transforms('val', resolution)

    n_total = len(full_dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=generator).tolist()
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    class TransformDataset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            img_path, label = self.subset.dataset.samples[self.subset.indices[idx]]
            img = Image.open(img_path).convert('RGB')
            if self.transform is not None:
                img = self.transform(img)
            return img, label

    train_dataset = TransformDataset(train_dataset, train_transform)
    val_dataset = TransformDataset(val_dataset, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True, drop_last=False)

    num_classes = len(full_dataset.class_to_idx)
    class_to_idx = full_dataset.class_to_idx

    return train_loader, val_loader, num_classes, class_to_idx