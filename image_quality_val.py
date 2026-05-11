import os
import sys
import io
import json
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_resnet import build_resnet
from util import load_checkpoint

TEST_DIR = 'test_datasets'
MODEL_PATH = 'dist/best_model.pth'
OUTPUT_DIR = 'quality_val_results'
REAL_SAVE_DIR = os.path.join(OUTPUT_DIR, 'processed_real')
FAKE_SAVE_DIR = os.path.join(OUTPUT_DIR, 'processed_fake')
CHART_PATH = os.path.join(OUTPUT_DIR, 'detection_results.png')
JSON_PATH = os.path.join(OUTPUT_DIR, 'detection_results.json')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

REAL_KEYWORDS = {'real', 'img'}
FAKE_KEYWORDS = {'fake'}

SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def is_real_by_name(filename):
    stem = os.path.splitext(filename)[0].lower()
    for kw in REAL_KEYWORDS:
        if kw in stem:
            return True
    return False


def is_fake_by_name(filename):
    stem = os.path.splitext(filename)[0].lower()
    for kw in FAKE_KEYWORDS:
        if kw in stem:
            return True
    if stem.replace('_', '').replace('-', '').isdigit():
        return True
    return False


def apply_jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality, subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def apply_scale(img, factor):
    w, h = img.size
    nw, nh = max(1, int(w * factor)), max(1, int(h * factor))
    return img.resize((nw, nh), Image.LANCZOS)


def apply_gaussian_noise(img, std=25):
    arr = np.array(img, dtype=np.float32)
    noise = np.random.randn(*arr.shape) * std
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_block_drop(img, max_blocks=3, max_area_ratio=0.15):
    arr = np.array(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    total_area = h * w
    n_blocks = np.random.randint(1, max_blocks + 1)
    for _ in range(n_blocks):
        bh = np.random.randint(max(8, h // 16), max(8, h // 4))
        bw = np.random.randint(max(8, w // 16), max(8, w // 4))
        if bh * bw > total_area * max_area_ratio:
            bh = int(np.sqrt(total_area * max_area_ratio))
            bw = bh
        x = np.random.randint(0, max(1, w - bw))
        y = np.random.randint(0, max(1, h - bh))
        arr[y:y + bh, x:x + bw] = 0
    return Image.fromarray(arr)


def get_combinations():
    return [
        ('JPEG_q95', lambda img: apply_jpeg(img, 95)),
        ('JPEG_q65', lambda img: apply_jpeg(img, 65)),
        ('JPEG_q35', lambda img: apply_jpeg(img, 35)),
        ('Scale_0.75', lambda img: apply_scale(img, 0.75)),
        ('Scale_0.5', lambda img: apply_scale(img, 0.5)),
        ('GaussianNoise', lambda img: apply_gaussian_noise(img)),
        ('BlockDrop', lambda img: apply_block_drop(img)),
        ('JPEG65+Scale075+Noise', lambda img: apply_jpeg(apply_scale(apply_gaussian_noise(img), 0.75), 65)),
        ('JPEG35+Scale05+Drop', lambda img: apply_jpeg(apply_block_drop(apply_scale(img, 0.5)), 35)),
        ('JPEG95+Noise+Drop', lambda img: apply_block_drop(apply_gaussian_noise(apply_jpeg(img, 95)))),
    ]


def load_model(model_path):
    print(f'Loading model from {model_path}...')
    checkpoint = load_checkpoint(model_path, DEVICE)
    if 'class_to_idx' in checkpoint:
        class_to_idx = checkpoint['class_to_idx']
        class_to_idx = {k: int(v) if isinstance(v, str) and v.isdigit() else v
                        for k, v in class_to_idx.items()}
    else:
        json_path = os.path.join(os.path.dirname(model_path), 'class_to_idx.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                class_to_idx = json.load(f)
        else:
            raise RuntimeError("Cannot find class mapping.")
    num_classes = len(class_to_idx)
    config = checkpoint.get('config', {})
    fine_tune = config.get('fine_tune', 'full')
    resolution = config.get('resolution', 224)
    model = build_resnet(num_classes=num_classes, pretrained=False, fine_tune=fine_tune).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    transform = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print(f'Classes: {class_to_idx}')
    return model, idx_to_class, transform


def process_image(img_path, save_dir, label, combinations):
    basename = os.path.splitext(os.path.basename(img_path))[0]
    img = Image.open(img_path).convert('RGB')
    results = [('Original', img.copy())]

    print(f'\n=== Processing: {os.path.basename(img_path)} ({label}) ===')
    print(f'  [0] Original - no processing')

    for i, (name, func) in enumerate(combinations, 1):
        processed = func(img.copy())
        fname = f'{basename}_{name}.png'
        fpath = os.path.join(save_dir, fname)
        processed.save(fpath)
        results.append((name, processed))
        print(f'  [{i}] {fname} <- {name}')

    return results


def generate_composite(results, save_path, title, combinations):
    n = len(results)
    cols = 4
    rows = 4
    cell_w, cell_h = 300, 250
    title_h = 50
    gap = 5
    canvas_w = cols * (cell_w + gap) + gap
    canvas_h = title_h + rows * (cell_h + gap) + gap
    canvas = Image.new('RGB', (canvas_w, canvas_h), (240, 240, 240))

    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        small_font = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        small_font = font

    draw.text((10, 5), title, fill=(0, 0, 0), font=ImageFont.truetype("arial.ttf", 20) if 'arial' in str(font) else font)

    names = [r[0] for r in results]
    imgs = [r[1] for r in results]

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= n:
                break
            x = gap + c * (cell_w + gap)
            y = title_h + gap + r * (cell_h + gap)
            thumb = imgs[idx].copy()
            thumb.thumbnail((cell_w - 10, cell_h - 30), Image.LANCZOS)
            ox = x + (cell_w - thumb.width) // 2
            oy = y + 5
            canvas.paste(thumb, (ox, oy))
            label_text = names[idx]
            if len(label_text) > 22:
                label_text = label_text[:20] + '..'
            draw.text((x + 5, y + cell_h - 22), label_text, fill=(0, 0, 0), font=small_font)
            idx += 1

    canvas.save(save_path)
    print(f'Composite saved: {save_path}')


def classify_results(results_dir, model, idx_to_class, transform):
    model.eval()
    supported = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    files = sorted([f for f in os.listdir(results_dir) if os.path.splitext(f)[1].lower() in supported])

    records = []
    for f in files:
        fpath = os.path.join(results_dir, f)
        img = Image.open(fpath).convert('RGB')
        tensor = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)
            pred_idx = logits.argmax(dim=1).item()
            pred_class = idx_to_class[pred_idx]
            confidence = probs[0, pred_idx].item()
        all_probs = {idx_to_class[i]: probs[0, i].item() for i in range(len(idx_to_class))}
        records.append({'file': f, 'pred_class': pred_class, 'confidence': confidence, 'all_probs': all_probs})
        parts = os.path.splitext(f)[0].split('_', 1)
        stem = parts[0]
        degradation = parts[1] if len(parts) > 1 else 'Original'
        probs_str = ', '.join([f'{k}={v:.3f}' for k, v in all_probs.items()])
        print(f'  {f}: {pred_class} (conf={confidence:.3f}) [{probs_str}]')

    return records


def build_chart(records, chart_path, category):
    degradation_map = {}
    for rec in records:
        parts = os.path.splitext(rec['file'])[0].split('_', 1)
        deg = parts[1] if len(parts) > 1 else 'Original'
        if deg not in degradation_map:
            degradation_map[deg] = []
        probs = rec['all_probs']
        real_prob = probs.get('real', 0.0)
        fake_prob = 1.0 - real_prob
        is_correct = (category == 'real' and rec['pred_class'] == 'real') or \
                     (category == 'fake' and rec['pred_class'] != 'real')
        degradation_map[deg].append({
            'real_prob': real_prob,
            'fake_prob': fake_prob,
            'is_correct': is_correct,
            'pred_class': rec['pred_class'],
        })

    order = ['Original', 'JPEG_q95', 'JPEG_q65', 'JPEG_q35',
             'Scale_0.75', 'Scale_0.5', 'GaussianNoise', 'BlockDrop',
             'JPEG65+Scale075+Noise', 'JPEG35+Scale05+Drop', 'JPEG95+Noise+Drop']

    degs = [d for d in order if d in degradation_map]
    n = len(degs)
    x = np.arange(n)
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    real_means = [np.mean([d['real_prob'] for d in degradation_map[deg]]) for deg in degs]
    fake_means = [np.mean([d['fake_prob'] for d in degradation_map[deg]]) for deg in degs]
    bars1 = ax1.bar(x - width / 2, real_means, width, label='Real Probability', color='#4CAF50')
    bars2 = ax1.bar(x + width / 2, fake_means, width, label='Fake Probability', color='#F44336')
    ax1.set_xlabel('Degradation Type')
    ax1.set_ylabel('Mean Probability')
    ax1.set_title(f'{category.capitalize()} - Average Prediction Probability by Degradation')
    ax1.set_xticks(x)
    ax1.set_xticklabels(degs, rotation=30, ha='right', fontsize=9)
    ax1.legend()
    ax1.set_ylim(0, 1.05)

    accuracies = [np.mean([d['is_correct'] for d in degradation_map[deg]]) * 100 for deg in degs]
    colors = ['#4CAF50' if a >= 50 else '#F44336' for a in accuracies]
    ax2.bar(x, accuracies, color=colors)
    ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% baseline')
    ax2.set_xlabel('Degradation Type')
    ax2.set_ylabel('Detection Accuracy (%)')
    ax2.set_title(f'{category.capitalize()} - Detection Accuracy by Degradation')
    ax2.set_xticks(x)
    ax2.set_xticklabels(degs, rotation=30, ha='right', fontsize=9)
    ax2.set_ylim(0, 105)
    for i, v in enumerate(accuracies):
        ax2.text(i, v + 1, f'{v:.0f}%', ha='center', fontsize=8, fontweight='bold')
    ax2.legend()

    plt.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f'Chart saved: {chart_path}')


def main():
    os.makedirs(REAL_SAVE_DIR, exist_ok=True)
    os.makedirs(FAKE_SAVE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_files = sorted(os.listdir(TEST_DIR))
    image_files = [f for f in all_files if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS]

    if not image_files:
        print(f'No images found in {TEST_DIR}')
        return

    real_src = []
    fake_src = []
    unknown_src = []
    for f in image_files:
        if is_real_by_name(f):
            real_src.append(f)
        elif is_fake_by_name(f):
            fake_src.append(f)
        else:
            unknown_src.append(f)

    print(f'Real images: {real_src}')
    print(f'Fake images: {fake_src}')
    print(f'Unknown images: {unknown_src}')
    fake_src.extend(unknown_src)

    combinations = get_combinations()

    all_real_results = []
    for f in real_src:
        img_path = os.path.join(TEST_DIR, f)
        results = process_image(img_path, REAL_SAVE_DIR, 'real', combinations)
        all_real_results.append((f, results))

    all_fake_results = []
    for f in fake_src:
        img_path = os.path.join(TEST_DIR, f)
        results = process_image(img_path, FAKE_SAVE_DIR, 'fake', combinations)
        all_fake_results.append((f, results))

    if all_real_results:
        generate_composite(all_real_results[0][1],
                           os.path.join(OUTPUT_DIR, 'sample_real_composite.png'), 'Real Image Sample', combinations)
    if all_fake_results:
        generate_composite(all_fake_results[0][1],
                           os.path.join(OUTPUT_DIR, 'sample_fake_composite.png'), 'Fake Image Sample', combinations)

    print('\n' + '=' * 70)
    print('Loading classification model...')
    model, idx_to_class, transform = load_model(MODEL_PATH)

    print('\n--- Classifying Real Images ---')
    real_records = classify_results(REAL_SAVE_DIR, model, idx_to_class, transform)

    print('\n--- Classifying Fake Images ---')
    fake_records = classify_results(FAKE_SAVE_DIR, model, idx_to_class, transform)

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    build_chart(real_records, os.path.join(OUTPUT_DIR, 'chart_real.png'), 'real')
    build_chart(fake_records, os.path.join(OUTPUT_DIR, 'chart_fake.png'), 'fake')

    summary = {
        'real_images': real_src,
        'fake_images': fake_src,
        'total_processed': len(real_records) + len(fake_records),
        'real_detection': {},
        'fake_detection': {},
    }
    for rec in real_records:
        parts = os.path.splitext(rec['file'])[0].split('_', 1)
        deg = parts[1] if len(parts) > 1 else 'Original'
        if deg not in summary['real_detection']:
            summary['real_detection'][deg] = []
        summary['real_detection'][deg].append(rec['pred_class'])
    for rec in fake_records:
        parts = os.path.splitext(rec['file'])[0].split('_', 1)
        deg = parts[1] if len(parts) > 1 else 'Original'
        if deg not in summary['fake_detection']:
            summary['fake_detection'][deg] = []
        summary['fake_detection'][deg].append(rec['pred_class'])

    with open(JSON_PATH, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\nResults saved to {JSON_PATH}')

    print('\n' + '=' * 70)
    print('DETECTION SUMMARY')
    print('=' * 70)
    order = ['Original', 'JPEG_q95', 'JPEG_q65', 'JPEG_q35',
             'Scale_0.75', 'Scale_0.5', 'GaussianNoise', 'BlockDrop',
             'JPEG65+Scale075+Noise', 'JPEG35+Scale05+Drop', 'JPEG95+Noise+Drop']
    print(f'\n{"Degradation":<28} {"Real Acc":>10} {"Fake Acc":>10}')
    print('-' * 50)
    for deg in order:
        r_acc = 'N/A'
        if deg in summary['real_detection']:
            labels = summary['real_detection'][deg]
            correct = sum(1 for l in labels if l == 'real')
            r_acc = f'{correct}/{len(labels)}'
        f_acc = 'N/A'
        if deg in summary['fake_detection']:
            labels = summary['fake_detection'][deg]
            correct = sum(1 for l in labels if l != 'real')
            f_acc = f'{correct}/{len(labels)}'
        print(f'{deg:<28} {r_acc:>10} {f_acc:>10}')

    print(f'\nAll result charts saved to: {OUTPUT_DIR}/')


if __name__ == '__main__':
    main()
