"""
最终目标检测模型训练脚本 (基于大量自动采集的数据集)
功能：
1. 读取 datasets/auto_collect/dataset.yaml
2. 继承 models/foam_v1_best.pt 或官方 yolo11n.pt 进行深度训练 (建议 100~200 epochs)
3. 训练完成后，自动将最佳模型拷贝至 models/foam_final_best.pt
"""

import os
import shutil
import argparse
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_YAML = os.path.join(BASE_DIR, "datasets", "auto_collect", "dataset.yaml")
OUTPUT_MODEL_DIR = os.path.join(BASE_DIR, "models")
FINAL_BEST_PT = os.path.join(OUTPUT_MODEL_DIR, "foam_final_best.pt")

def main():
    parser = argparse.ArgumentParser(description="训练最终目标检测模型")
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数 (默认 60 轮)")
    parser.add_argument("--batch", type=int, default=8, help="批次大小 (默认 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸 (默认 640)")
    args = parser.parse_args()

    print("=" * 60)
    print("【训练最终高精度模型 (Final Training)】")
    print(f"训练轮数: {args.epochs} | 批次大小: {args.batch} | 图像尺寸: {args.imgsz}")
    print("=" * 60)

    # 优先加载预训练的 V1 权重，没有则使用基础权重
    v1_weights = os.path.join(OUTPUT_MODEL_DIR, "foam_v1_best.pt")
    if os.path.exists(v1_weights):
        init_weights = v1_weights
        print(f"✅ 使用 V1 预训练权重作为底模: {init_weights}")
    else:
        init_weights = os.path.join(BASE_DIR, "yolo11n.pt")
        print(f"ℹ️ 使用官方 yolo11n.pt 作为底模: {init_weights}")

    model = YOLO(init_weights)

    # 启动训练
    print(f"\n开始训练模型 ({args.epochs} Epochs)...")
    results = model.train(
        data=DATASET_YAML,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        project=os.path.join(BASE_DIR, "runs", "train"),
        name="foam_final",
        exist_ok=True,
        verbose=True
    )

    best_pt = os.path.join(BASE_DIR, "runs", "train", "foam_final", "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
        shutil.copy(best_pt, FINAL_BEST_PT)
        print("\n" + "=" * 60)
        print("🎉 最终生产模型训练完成！")
        print(f"最优模型已保存至: {FINAL_BEST_PT}")
        print("您可以在 UI 界面中直接加载此模型进行高精度目标识别与抓取！")
        print("=" * 60)
    else:
        print("⚠️ 训练结束，未在预期路径找到 best.pt，请查看 runs/train/foam_final/ 目录。")

if __name__ == "__main__":
    main()
