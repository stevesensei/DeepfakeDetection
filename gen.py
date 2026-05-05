import os
import subprocess
import time
# =========================
# ⭐ 用户输入（核心）
# =========================

STUDIOGAN_ROOT = "E:/paper/PyTorch-StudioGAN"   # StudioGAN根目录
PYTHON_ENV = "E:/paper/DeepfakeDetection/.venv/Scripts/python.exe"         # 虚拟环境python
OUTPUT_ROOT = "E:/paper/DeepfakeDetection/datasets"           # 输出目录
PROJECT_PATH = "E:/paper/DeepfakeDetection/"

NUM_IMAGES = 10000
BATCH_SIZE = 20

# =========================
# 模型分类
# =========================

GAN_MODELS = {
    "SNGAN": {
        "cfg": "configs/SNGAN.yaml",
        "ckpt": "checkpoints/sngan"
    },
    "BigGAN": {
        "cfg": "configs/BIGGAN.yaml",
        "ckpt": "checkpoints/biggan"
    },
    "StyleGAN": {
        "cfg": "configs/StyleGAN2.yaml",
        "ckpt": "checkpoints/stylegan2"
    },
    "DCGAN": {
        "cfg": "configs/DCGAN.yaml",
        "ckpt": "checkpoints/dcgan"
    }
}

# =========================
# 核心函数
# =========================

def run_generation(model_name, cfg, ckpt):
    print(f"\n🚀 Generating {model_name}...")

    base_dir = os.path.join(OUTPUT_ROOT, model_name)
    os.makedirs(base_dir, exist_ok=True)

    cfg_path = os.path.join(PROJECT_PATH, cfg)
    ckpt_path = os.path.join(PROJECT_PATH, ckpt)

    loops = NUM_IMAGES // BATCH_SIZE

    save_dir = os.path.join(base_dir, f"run_1")

    cmd = [
        PYTHON_ENV,
        os.path.join(STUDIOGAN_ROOT, "src/main.py"),
        "-v",
        "-sf",
        "-sf_num","1000",
        "-cfg", cfg_path,
        "-ckpt", ckpt_path,
        "-save", save_dir,
        "-data", "E:/paper/DeepfakeDetection/datasets"
    ]

    subprocess.run(cmd)
    time.sleep(2)



# =========================
# flatten + resize
# =========================

from PIL import Image
import torchvision.transforms as T

resize = T.Resize((128, 128))

def postprocess_images(root):
    print(f"Post-processing {root}...")

    # flatten
    for subdir, _, files in os.walk(root):
        for f in files:
            if f.endswith(".png"):
                src = os.path.join(subdir, f)
                dst = os.path.join(root, f)
                if src != dst:
                    os.rename(src, dst)

    # resize
    for f in os.listdir(root):
        if f.endswith(".png"):
            path = os.path.join(root, f)
            img = Image.open(path).convert("RGB")
            img = resize(img)
            img.save(path)


# =========================
# 主流程
# =========================

def main():
    for name, info in GAN_MODELS.items():
        run_generation(name, info["cfg"], info["ckpt"])
        postprocess_images(os.path.join(OUTPUT_ROOT, name))

    print("\n✅ All GAN datasets generated successfully!")


if __name__ == "__main__":
    main()