import os
from PIL import Image
from tqdm import tqdm


SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def process_directory(dir_path, center_crop_size=512, target_size=256, overwrite=True):
    if not os.path.isdir(dir_path):
        print(f"Directory not found: {dir_path}")
        return 0

    files = sorted([
        f for f in os.listdir(dir_path)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
    ])
    print(f"Processing {len(files)} images in {dir_path}")

    count = 0
    for f in tqdm(files, desc=os.path.basename(dir_path)):
        filepath = os.path.join(dir_path, f)
        try:
            img = Image.open(filepath).convert('RGB')
            w, h = img.size

            if w != 1024 or h != 1024:
                continue
                continue

            # Center crop to center_crop_size x center_crop_size
            left = (w - center_crop_size) // 2
            upper = (h - center_crop_size) // 2
            img = img.crop((left, upper, left + center_crop_size, upper + center_crop_size))

            # Nearest-neighbor resize (no interpolation)
            img = img.resize((target_size, target_size), Image.NEAREST)

            if overwrite:
                img.save(filepath)
            else:
                name, ext = os.path.splitext(f)
                img.save(os.path.join(dir_path, f"{name}_scaled{ext}"))
            count += 1
        except Exception as e:
            print(f"  Error processing {f}: {e}")

    print(f"  Processed {count}/{len(files)} images")
    return count


def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))

    dirs_to_process = [
        os.path.join(project_dir, "datasets", "real"),
        os.path.join(project_dir, "datasets", "StyleGAN"),
    ]

    print("=" * 60)
    print("Dataset Scaling: 1024x1024 -> CenterCrop 512x512 -> Resize 256x256 (nearest)")
    print("=" * 60)

    total = 0
    for d in dirs_to_process:
        count = process_directory(d, center_crop_size=512, target_size=256, overwrite=True)
        total += count

    print(f"\nDone. Total processed: {total} images")


if __name__ == "__main__":
    main()