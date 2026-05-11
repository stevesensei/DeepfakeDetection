import os
import json
import argparse

import torch
from model_resnet import build_resnet
from util import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description='Export ResNet GAN Classifier to ONNX')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint (.pth)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for ONNX file (default: same as model_path)')
    parser.add_argument('--output_name', type=str, default='resnet_gan_classifier.onnx',
                        help='Output ONNX file name')
    parser.add_argument('--resolution', type=int, default=224,
                        help='Input image resolution (must match training)')
    parser.add_argument('--opset_version', type=int, default=14,
                        help='ONNX opset version')
    parser.add_argument('--simplify', action='store_true', default=False,
                        help='Simplify ONNX model using onnxsim')
    parser.add_argument('--verify', action='store_true', default=False,
                        help='Verify exported ONNX model with onnx runtime')
    parser.add_argument('--gpu', type=int, default=-1,
                        help='GPU device index (-1 for CPU)')

    args = parser.parse_args()

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')

    print(f'Loading checkpoint from {args.model_path}...')
    checkpoint = load_checkpoint(args.model_path, device)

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
            raise RuntimeError("Cannot find class mapping.")

    num_classes = len(class_to_idx)
    config = checkpoint.get('config', {})
    fine_tune = config.get('fine_tune', 'full')
    resolution = config.get('resolution', args.resolution)

    print(f'Number of classes: {num_classes}')
    print(f'Class mapping: {class_to_idx}')
    print(f'Fine-tune mode: {fine_tune}')
    print(f'Resolution: {resolution}')

    model = build_resnet(
        num_classes=num_classes,
        pretrained=False,
        fine_tune=fine_tune,
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    dummy_input = torch.randn(1, 3, resolution, resolution, device=device)

    if args.output_dir is None:
        args.output_dir = os.path.dirname(args.model_path)
    os.makedirs(args.output_dir, exist_ok=True)

    onnx_path = os.path.join(args.output_dir, args.output_name)

    print(f'Exporting ONNX to {onnx_path} (opset={args.opset_version})...')
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=args.opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        },
    )
    print(f'ONNX model saved to {onnx_path}')

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    labels_path = os.path.join(args.output_dir, os.path.splitext(args.output_name)[0] + '_labels.json')
    with open(labels_path, 'w') as f:
        json.dump(idx_to_class, f, indent=2)
    print(f'Labels saved to {labels_path}')

    meta_path = os.path.join(args.output_dir, os.path.splitext(args.output_name)[0] + '_meta.json')
    with open(meta_path, 'w') as f:
        json.dump({
            'num_classes': num_classes,
            'resolution': resolution,
            'fine_tune': fine_tune,
            'class_to_idx': class_to_idx,
            'model_type': 'resnet18',
            'input_name': 'input',
            'output_name': 'output',
            'normalize': {
                'mean': [0.485, 0.456, 0.406],
                'std': [0.229, 0.224, 0.225],
            },
        }, f, indent=2)
    print(f'Meta info saved to {meta_path}')

    if args.verify:
        import onnx
        print('Verifying ONNX model...')
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print('ONNX model check passed.')

        try:
            import onnxruntime as ort
            print('Running inference verification with ONNX Runtime...')
            sess = ort.InferenceSession(onnx_path)
            ort_inputs = {sess.get_inputs()[0].name: dummy_input.cpu().numpy()}
            ort_outputs = sess.run(None, ort_inputs)

            with torch.no_grad():
                torch_output = model(dummy_input)

            max_diff = (torch_output.cpu().numpy() - ort_outputs[0]).max()
            print(f'Max absolute difference between PyTorch and ONNX Runtime: {max_diff:.6f}')
            if max_diff < 1e-4:
                print('Verification PASSED: outputs match.')
            else:
                print(f'WARNING: output difference {max_diff:.6f} exceeds 1e-4 threshold.')
        except ImportError:
            print('onnxruntime not installed, skipping runtime verification.')

    if args.simplify:
        try:
            from onnxsim import simplify
            import onnx
            print('Simplifying ONNX model...')
            onnx_model = onnx.load(onnx_path)
            model_simplified, check = simplify(onnx_model)
            if check:
                onnx.save(model_simplified, onnx_path)
                print(f'Simplified ONNX model saved to {onnx_path}')
            else:
                print('Simplification check failed, keeping original model.')
        except ImportError:
            print('onnxsim not installed, skipping simplification. Install with: pip install onnx-simplifier')

    total_params = sum(p.numel() for p in model.parameters())
    print(f'\nExport complete.')
    print(f'  Model: ResNet-18 ({fine_tune})')
    print(f'  Total parameters: {total_params:,}')
    print(f'  Input shape: [batch_size, 3, {resolution}, {resolution}]')
    print(f'  Output shape: [batch_size, {num_classes}]')
    print(f'  ONNX file: {onnx_path}')


if __name__ == '__main__':
    main()