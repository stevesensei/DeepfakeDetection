import os
import json
import argparse

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from model import C_patch
from util import load_checkpoint


def classify_single_image(model, image_path, transform, device, class_to_idx):
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = logits.argmax(dim=1).item()
        pred_class = idx_to_class[pred_idx]
        confidence = probs[0, pred_idx].item()

    print(f"Image: {image_path}")
    print(f"Predicted as: {pred_class} (confidence: {confidence:.4f})")
    print("All probabilities:")
    for idx, cls_name in idx_to_class.items():
        prob = probs[0, idx].item()
        print(f"  {cls_name}: {prob:.4f}")

    return pred_class, confidence


def classify_directory(model, image_dir, transform, device, class_to_idx):
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    supported_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    image_files = []
    for f in sorted(os.listdir(image_dir)):
        if os.path.splitext(f)[1].lower() in supported_exts:
            image_files.append(os.path.join(image_dir, f))

    if len(image_files) == 0:
        print(f"No images found in {image_dir}")
        return

    count_dict = {cls: 0 for cls in class_to_idx.keys()}
    total = len(image_files)

    for count, image_path in enumerate(image_files):
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_tensor)
            pred_idx = logits.argmax(dim=1).item()
            pred_class = idx_to_class[pred_idx]

        count_dict[pred_class] += 1

        if (count + 1) % 100 == 0 or (count + 1) == total:
            print(f"Classifying {count + 1}/{total}: {os.path.basename(image_path)} -> {pred_class}")

    print("\n" + "=" * 60)
    print("Classification Results:")
    print("=" * 60)
    for cls_name in sorted(count_dict.keys()):
        count = count_dict[cls_name]
        percentage = count / total * 100.0
        print(f"  {cls_name}: {count}/{total} = {percentage:.2f}%")
    print("=" * 60)

    return count_dict


def main():
    parser = argparse.ArgumentParser(description='GAN Fingerprints Classifier Testing')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint (.pth)')
    parser.add_argument('--input_path', type=str, required=True,
                        help='Path to a single image or a directory of images')
    parser.add_argument('--resolution', type=int, default=128,
                        help='Input image resolution (must match training)')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device index (-1 for CPU)')

    args = parser.parse_args()

    # Device
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')

    # Load checkpoint
    print(f'Loading model from {args.model_path}...')
    checkpoint = load_checkpoint(args.model_path, device)

    # Load class mapping (prefer from checkpoint, fallback to file)
    if 'class_to_idx' in checkpoint:
        class_to_idx = checkpoint['class_to_idx']
        # JSON keys are strings; convert numeric values back to int if needed
        class_to_idx = {k: int(v) if isinstance(v, str) and v.isdigit() else v
                        for k, v in class_to_idx.items()}
    else:
        # Try to load from same directory
        json_path = os.path.join(os.path.dirname(args.model_path), 'class_to_idx.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                class_to_idx = json.load(f)
        else:
            raise RuntimeError("Cannot find class mapping. Ensure class_to_idx.json exists.")

    num_classes = len(class_to_idx)
    print(f'Number of classes: {num_classes}')
    print(f'Class mapping: {class_to_idx}')

    # Load config from checkpoint if available
    config = checkpoint.get('config', {})
    fmap_base = config.get('fmap_base', 1024)
    fmap_max = config.get('fmap_max', 512)
    fmap_decay = config.get('fmap_decay', 1.0)
    latent_res = config.get('latent_res', -1)
    mode = config.get('mode', 'postpool')
    switching_res = config.get('switching_res', 4)
    mbstd_group_size = config.get('mbstd_group_size', 0)
    resolution = config.get('resolution', args.resolution)

    # Build model
    model = C_patch(
        num_channels=3,
        resolution=resolution,
        label_size=num_classes,
        fmap_base=fmap_base,
        fmap_decay=fmap_decay,
        fmap_max=fmap_max,
        latent_res=latent_res,
        mode=mode,
        switching_res=switching_res,
        use_wscale=True,
        mbstd_group_size=mbstd_group_size,
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Transform (same as validation transform)
    transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    # Classify
    if os.path.isfile(args.input_path):
        classify_single_image(model, args.input_path, transform, device, class_to_idx)
    elif os.path.isdir(args.input_path):
        classify_directory(model, args.input_path, transform, device, class_to_idx)
    else:
        print(f"Error: {args.input_path} is not a valid file or directory.")


if __name__ == '__main__':
    main()