import os
import random
from PIL import Image
from tqdm import tqdm


def split_stargan_images(src_dir, dst_dir, tile_size=256, seed=1000):
    os.makedirs(dst_dir, exist_ok=True)

    files = sorted([
        f for f in os.listdir(src_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
    ])
    print(f"Found {len(files)} source images in {src_dir}")

    img_w, img_h = 1536, 4096
    cols = img_w // tile_size  # 6
    rows = img_h // tile_size  # 16

    if img_w % tile_size != 0 or img_h % tile_size != 0:
        print(f"Warning: image size {img_w}x{img_h} is not evenly divisible by {tile_size}")

    skip_cols = {0, cols - 1}  # skip first and last column of each row
    kept_cols = [c for c in range(cols) if c not in skip_cols]  # [1, 2, 3, 4]
    tiles_per_image = rows * len(kept_cols)  # 16 * 4 = 64
    print(f"Grid: {cols}x{rows}, keeping columns {kept_cols} ({len(kept_cols)} per row)")
    print(f"Expected {tiles_per_image} tiles per image, ~{tiles_per_image * len(files)} total")

    all_tiles = []
    for f in tqdm(files, desc="Splitting"):
        img = Image.open(os.path.join(src_dir, f))
        for r in range(rows):
            for c in kept_cols:
                left = c * tile_size
                upper = r * tile_size
                right = left + tile_size
                lower = upper + tile_size
                tile = img.crop((left, upper, right, lower))
                all_tiles.append(tile)

    print(f"Total tiles: {len(all_tiles)}")

    random.seed(seed)
    random.shuffle(all_tiles)

    for idx, tile in enumerate(tqdm(all_tiles, desc="Saving"), start=1):
        tile.save(os.path.join(dst_dir, f"{idx}.png"))

    print(f"Saved {len(all_tiles)} tiles to {dst_dir}")


if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(project_dir, "StarGAN_PreData")
    dst_dir = os.path.join(project_dir, "datasets", "StarGAN")

    split_stargan_images(src_dir, dst_dir, tile_size=256, seed=1000)