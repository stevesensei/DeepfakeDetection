import os
import sys
from PIL import Image

# 默认数据集目录
DATASET_DIR = 'datasets'
# 裁剪中心点坐标
CROP_CENTER_X = 89
CROP_CENTER_Y = 121
# 裁剪尺寸
CROP_SIZE = 128
CROP_LEFT = CROP_CENTER_X - CROP_SIZE // 2
CROP_UPPER = CROP_CENTER_Y - CROP_SIZE // 2
CROP_RIGHT = CROP_CENTER_X + CROP_SIZE // 2
CROP_LOWER = CROP_CENTER_Y + CROP_SIZE // 2
CROP_BOX = (CROP_LEFT, CROP_UPPER, CROP_RIGHT, CROP_LOWER)
# 支持的扩展名
SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png'}
# 处理过后缀标签
PROCESSED_TAG = '_processed'


def get_image_files(directory):
    """递归获取目录下所有支持的图片文件路径列表"""
    image_files = []
    for root, _, files in os.walk(directory):
        for f in files:
            _, ext = os.path.splitext(f)
            if ext.lower() in SUPPORTED_EXTS:
                image_files.append(os.path.join(root, f))
    return image_files


def process_image(filepath):
    """
    对单张图片执行裁剪、覆盖保存，并在文件名末尾添加处理标签。
    返回 (success: bool, skipped: bool)
    """
    dir_name = os.path.dirname(filepath)
    basename = os.path.basename(filepath)
    name, ext = os.path.splitext(basename)

    # 跳过已处理过的文件
    if name.endswith(PROCESSED_TAG):
        print(f'[SKIP] Already processed: {filepath}')
        return False, True

    try:
        with Image.open(filepath) as img:
            # 裁剪指定区域（left, upper, right, lower）
            cropped = img.crop(CROP_BOX)
            # 直接覆盖原图
            cropped.save(filepath)

        # 在原文件名末尾加标签后重命名，防止重启时重复处理
        new_name = name + PROCESSED_TAG + ext
        new_path = os.path.join(dir_name, new_name)

        # 若目标文件已存在（意外情况），先删除再重命名
        if os.path.exists(new_path):
            os.remove(new_path)

        os.rename(filepath, new_path)
        print(f'[OK] {basename}  ->  {new_name}')
        return True, False

    except Exception as e:
        print(f'[ERROR] Failed to process {filepath}: {e}')
        return False, False


def main():
    dataset_dir = DATASET_DIR

    # 目录自适应：若默认目录不存在，尝试另一常见写法
    if not os.path.isdir(dataset_dir):
        alt_dir = 'dataset' if dataset_dir == 'datasets' else 'datasets'
        if os.path.isdir(alt_dir):
            print(f'Warning: "{dataset_dir}" not found, using "{alt_dir}" instead.')
            dataset_dir = alt_dir
        else:
            print(f'Error: Dataset directory "{dataset_dir}" not found.')
            sys.exit(1)

    image_files = get_image_files(dataset_dir)
    if not image_files:
        print(f'No supported images (jpg/jpeg/png) found in "{dataset_dir}".')
        return

    print(f'Found {len(image_files)} image(s) in "{dataset_dir}".')
    print(f'Crop box: {CROP_BOX} (size={CROP_SIZE}x{CROP_SIZE})')
    print('Processing...\n')

    success_count = 0
    skip_count = 0
    fail_count = 0

    for filepath in image_files:
        ok, skipped = process_image(filepath)
        if skipped:
            skip_count += 1
        elif ok:
            success_count += 1
        else:
            fail_count += 1

    print(f'\nDone. Success: {success_count}, Skipped: {skip_count}, Failed: {fail_count}')


if __name__ == '__main__':
    main()
