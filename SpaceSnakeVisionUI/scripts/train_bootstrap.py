"""
第一阶段：小批量数据快速微调训练脚本 (Bootstrap Training)
功能：
1. 自动生成 datasets/bootstrap/dataset.yaml
2. 基于官方 yolo11n.pt 快速微调 50 轮
3. 训练完成后，自动将最佳模型拷贝到 models/foam_v1_best.pt，供下一阶段自动打标调用
"""

import os
import shutil
from ultralytics import YOLO

# 根目录与路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "datasets", "bootstrap")
IMAGES_DIR = os.path.join(DATASET_DIR, "images", "train")
LABELS_DIR = os.path.join(DATASET_DIR, "labels", "train")
YAML_PATH = os.path.join(DATASET_DIR, "dataset.yaml")
OUTPUT_MODEL_DIR = os.path.join(BASE_DIR, "models")
FINAL_MODEL_PATH = os.path.join(OUTPUT_MODEL_DIR, "foam_v1_best.pt")

def check_dataset():
    if not os.path.exists(IMAGES_DIR):
        print(f"错误: 找不到图像目录 {IMAGES_DIR}")
        return False
    images = [f for f in os.listdir(IMAGES_DIR) if f.endswith(('.jpg', '.png'))]
    labels = [f for f in os.listdir(LABELS_DIR) if f.endswith('.txt')] if os.path.exists(LABELS_DIR) else []
    print(f"检测到图像数量: {len(images)}，已标注标签数量: {len(labels)}")
    if len(images) == 0:
        print("错误: 图像目录为空！请先运行 collect_raw.py 采集至少 20~30 张图片。")
        return False
    if len(labels) == 0:
        print("错误: 尚未标注任何图片！请先运行 fast_annotate.py 完成标注。")
        return False
    return True

def create_yaml():
    os.makedirs(DATASET_DIR, exist_ok=True)
    # Windows 路径兼容写法 (正斜杠)
    train_path = IMAGES_DIR.replace("\\", "/")
    
    yaml_content = f"""# 自动生成的引导式微调配置
path: {DATASET_DIR.replace("\\", "/")}
train: images/train
val: images/train  # 样本量小时，验证集直接复用训练集

names:
  0: yellow_tea
  1: red_nongfu
  2: blue_nongfu
"""
    with open(YAML_PATH, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"已生成数据集配置文件: {YAML_PATH}")

def main():
    print("=" * 60)
    print("【第三步：训练 V1 基础模型 (Bootstrap Model)】")
    print("=" * 60)

    if not check_dataset():
        return

    create_yaml()

    # 优先使用项目根目录下的 yolo11n.pt，没有则自动下载
    init_weights = os.path.join(BASE_DIR, "yolo11n.pt")
    if not os.path.exists(init_weights):
        init_weights = "yolo11n.pt"

    print(f"\n正在加载预训练初始权重: {init_weights} ...")
    model = YOLO(init_weights)

    # 开启训练
    # 50 个 epoch，由于只有几十张图，CPU 几分钟内即可完成，GPU 只需数十秒
    print("\n开始训练微调模型 (50 Epochs)...")
    results = model.train(
        data=YAML_PATH,
        epochs=50,
        imgsz=640,
        batch=8,
        workers=0,
        project=os.path.join(BASE_DIR, "runs", "train"),
        name="foam_bootstrap",
        exist_ok=True,
        verbose=True
    )

    # 导出并保存最佳权重
    best_pt = os.path.join(BASE_DIR, "runs", "train", "foam_bootstrap", "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
        shutil.copy(best_pt, FINAL_MODEL_PATH)
        print("\n" + "=" * 60)
        print("🎉 恭喜！V1 预训练模型训练完成！")
        print(f"模型已保存至: {FINAL_MODEL_PATH}")
        print("现在您可以直接运行 auto_label.py 进行稳定、精准的高速自动打标了！")
        print("=" * 60)
    else:
        print("警告: 训练完成，但未找到 best.pt，请检查 runs/train/foam_bootstrap/weights 目录。")

if __name__ == "__main__":
    main()
