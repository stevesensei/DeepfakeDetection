import os
import json
import argparse

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from model_resnet import build_resnet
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
    for idx, cls_name in sorted(idx_to_class.items()):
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
        cnt = count_dict[cls_name]
        percentage = cnt / total * 100.0
        print(f"  {cls_name}: {cnt}/{total} = {percentage:.2f}%")
    print("=" * 60)

    return count_dict


def get_resnet_transforms(resolution=224):
    return transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def main():
    parser = argparse.ArgumentParser(description='ResNet GAN Fingerprints Classifier Testing')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint (.pth)')
    parser.add_argument('--input_path', type=str, required=True,
                        help='Path to a single image or a directory of images')
    parser.add_argument('--resolution', type=int, default=224,
                        help='Input image resolution (must match training, default 224 for ResNet)')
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

    # Load class mapping
    if 'class_to_idx' in checkpoint:
        class_to_idx = checkpoint['class_to_idx']
        class_to_idx = {k: int(v) if isinstance(v, str) and v.isdigit() else v
                        for k, v in class_to_idx.items()}
    else:
        json_path = os.path.join(os.path.dirname(args.model_path), 'class_to_idx.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                class_to_idx = json.load(f)
        else:
            raise RuntimeError("Cannot find class mapping. Ensure class_to_idx.json exists.")

    num_classes = len(class_to_idx)
    print(f'Number of classes: {num_classes}')
    print(f'Class mapping: {class_to_idx}')

    # Load config from checkpoint
    config = checkpoint.get('config', {})
    fine_tune = config.get('fine_tune', 'full')
    resolution = config.get('resolution', args.resolution)

    # Build model
    model = build_resnet(
        num_classes=num_classes,
        pretrained=False,
        fine_tune=fine_tune,
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f'Model: ResNet-18 (fine_tune={fine_tune}, resolution={resolution})')

    # Transform
    transform = get_resnet_transforms(resolution)

    # Classify
    if os.path.isfile(args.input_path):
        classify_single_image(model, args.input_path, transform, device, class_to_idx)
    elif os.path.isdir(args.input_path):
        classify_directory(model, args.input_path, transform, device, class_to_idx)
    else:
        print(f"Error: {args.input_path} is not a valid file or directory.")


if __name__ == '__main__':
    main()