import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json
import torch
import random
from pathlib import Path
import time
import warnings

warnings.filterwarnings('ignore')

print("=" * 60)
print("共享单车目标检测 - YOLOv8版本")
print("工作目录:", os.getcwd())
print("=" * 60)


# ============ 1. 安装和导入Ultralytics YOLOv8 ============
def setup_yolov8():
    """安装并设置YOLOv8"""
    print("设置YOLOv8环境...")

    try:
        from ultralytics import YOLO
        print("✓ YOLOv8已安装")
        return YOLO
    except ImportError:
        print("正在安装Ultralytics YOLOv8...")
        import subprocess
        import sys

        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
            from ultralytics import YOLO
            print("✓ YOLOv8安装成功")
            return YOLO
        except Exception as e:
            print(f"安装失败: {e}")
            print("请手动安装: pip install ultralytics")
            sys.exit(1)


# 设置YOLOv8
YOLO = setup_yolov8()

# 设置设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {device}")


# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


set_seed(42)


# ============ 2. 创建自行车检测数据集 ============
def create_bike_dataset():
    """创建自行车检测数据集（用于微调）"""
    print("\n1. 准备自行车检测数据集...")

    # 数据集目录结构
    dataset_dir = Path("./bike_dataset")
    dataset_dir.mkdir(exist_ok=True)

    # 创建目录结构
    (dataset_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    # 创建数据集配置文件
    data_yaml = f"""
    # Bike Dataset YAML
    path: {dataset_dir.absolute()}  # dataset root dir
    train: images/train  # train images (relative to 'path')
    val: images/val      # val images (relative to 'path')

    # Classes
    names:
      0: bicycle
      1: motorcycle  # 有时共享单车被识别为摩托车
        """

    with open(dataset_dir / "bike_dataset.yaml", "w", encoding="utf-8") as f:
        f.write(data_yaml)

    print(f"✓ 数据集结构创建完成: {dataset_dir}")
    print("注意: 需要添加真实的自行车图像进行微调")

    return dataset_dir / "bike_dataset.yaml"


# ============ 3. 下载和加载YOLOv8模型 ============
def load_yolov8_model():
    """加载YOLOv8预训练模型"""
    print("\n2. 加载YOLOv8模型...")

    try:
        # 加载YOLOv8n预训练模型（COCO数据集预训练）
        model = YOLO('yolov8n.pt')
        print("✓ YOLOv8n预训练模型加载成功")

        # 显示模型信息
        print(f"模型名称: {model.__class__.__name__}")
        print(f"模型类别数: {len(model.names)}")

        # 自行车在COCO数据集中的类别ID是1
        print("COCO类别中的自行车ID: 1 (bicycle)")

        return model
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("尝试从网络下载...")
        try:
            model = YOLO('https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt')
            print("✓ YOLOv8n模型下载并加载成功")
            return model
        except Exception as e2:
            print(f"下载失败: {e2}")
            # 创建本地模型
            model = YOLO('yolov8n.yaml')
            print("✓ 创建了新的YOLOv8n模型")
            return model


# ============ 4. 训练模型（微调） ============
def train_bike_detector(model):
    """训练自行车检测器"""
    print("\n3. 微调自行车检测模型...")

    # 检查是否有训练数据
    dataset_yaml = create_bike_dataset()

    # 检查是否有足够的训练数据
    train_images_dir = Path("./bike_dataset/images/train")
    if train_images_dir.exists() and len(list(train_images_dir.glob("*.*"))) > 10:
        print(f"找到 {len(list(train_images_dir.glob('*.*')))} 个训练图像")

        # 训练参数
        train_args = {
            'data': str(dataset_yaml),
            'epochs': 20,
            'imgsz': 640,
            'batch': 8,
            'device': device,
            'workers': 0 if os.name == 'nt' else 4,  # Windows上设置为0
            'patience': 10,
            'save': True,
            'save_period': 5,
            'project': 'bike_detection',
            'name': 'train_bike',
            'exist_ok': True,
            'pretrained': True,
            'optimizer': 'AdamW',
            'lr0': 0.001,
            'lrf': 0.01,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
        }

        print("开始训练...")
        try:
            results = model.train(**train_args)
            print("✓ 训练完成")

            # 获取最佳模型路径
            best_model_path = Path("bike_detection/train_bike/weights/best.pt")
            if best_model_path.exists():
                print(f"最佳模型已保存: {best_model_path}")
                return str(best_model_path)
            else:
                print("警告: 未找到最佳模型，使用最后保存的模型")
                last_model_path = Path("bike_detection/train_bike/weights/last.pt")
                if last_model_path.exists():
                    return str(last_model_path)

        except Exception as e:
            print(f"训练失败: {e}")
            print("将直接使用预训练模型进行检测")
    else:
        print("未找到足够的训练数据，跳过微调阶段")
        print("将直接使用预训练模型进行检测")

    return None


# ============ 5. 检测函数 ============
def detect_bikes_yolo(model, image_path, confidence_threshold=0.25, iou_threshold=0.45):
    """使用YOLOv8检测自行车"""
    if not os.path.exists(image_path):
        print(f"错误: 图像不存在 - {image_path}")
        return None, [], [], []

    print(f"检测图像: {image_path}")

    # 使用YOLOv8进行检测
    results = model(
        image_path,
        conf=confidence_threshold,
        iou=iou_threshold,
        device=device,
        verbose=False  # 不显示详细输出
    )

    # 解析结果
    boxes = []
    scores = []
    class_ids = []

    for result in results:
        if result.boxes is not None:
            # 获取检测框
            boxes_np = result.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            scores_np = result.boxes.conf.cpu().numpy()
            class_ids_np = result.boxes.cls.cpu().numpy().astype(int)

            # 过滤自行车类别（COCO中自行车ID=1）
            bike_indices = class_ids_np == 1

            boxes = boxes_np[bike_indices].tolist()
            scores = scores_np[bike_indices].tolist()
            class_ids = class_ids_np[bike_indices].tolist()

            print(f"检测到 {len(boxes)} 辆自行车")

    return results, boxes, scores, class_ids


# ============ 6. 可视化函数 ============
def visualize_yolo_results(results, output_path, show_labels=True):
    """可视化YOLOv8检测结果并保存"""
    if not results or len(results) == 0:
        print("没有检测结果")
        return False

    # 使用YOLOv8自带的绘图功能
    for i, result in enumerate(results):
        # 绘制检测结果
        plotted_image = result.plot(
            line_width=2,
            font_size=12,
            labels=show_labels,
            conf=True,
            pil=True
        )

        # 保存图像
        plotted_image.save(output_path)
        print(f"✓ 检测结果已保存: {output_path}")

        # 显示图像 - 标题改为英文
        plt.figure(figsize=(12, 8))
        plt.imshow(plotted_image)
        plt.axis('off')
        plt.title('Shared Bike Detection Results - YOLOv8', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

        return True

    return False


def create_detailed_visualization(image_path, boxes, scores, output_path):
    """创建详细的检测结果可视化"""
    if not boxes:
        print("没有检测到自行车")
        return False

    # 加载原始图像
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # 左侧：原始图像 - 标题改为英文
    ax1.imshow(image_rgb)
    ax1.set_title('Original Image', fontsize=14, fontweight='bold')
    ax1.axis('off')

    # 右侧：检测结果 - 标题改为英文
    ax2.imshow(image_rgb)

    # 绘制边界框
    for i, (box, score) in enumerate(zip(boxes, scores)):
        x_min, y_min, x_max, y_max = box

        # 绘制边界框
        rect = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=3, edgecolor='red', facecolor='none',
            linestyle='-', alpha=0.8
        )
        ax2.add_patch(rect)

        # 添加标签 - 使用英文标签
        label_text = f'Bike {i + 1}: {score:.3f}'
        ax2.text(
            x_min, y_min - 10,
            label_text,
            color='red', fontsize=11, fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='red',
                      boxstyle='round,pad=0.3')
        )

        # 标记中心点
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        ax2.plot(center_x, center_y, 'ro', markersize=8, alpha=0.7)

    ax2.set_title(f'Detection Results - {len(boxes)} Shared Bikes Detected',
                  fontsize=14, fontweight='bold')
    ax2.axis('off')

    # 保存图像
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    print(f"✓ 详细检测结果已保存: {output_path}")
    return True


# ============ 7. 主程序 ============
def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("开始共享单车检测流程")
    print("=" * 60)

    # 设置工作目录
    work_dir = Path("D:/Machine Vision/project4")
    work_dir.mkdir(parents=True, exist_ok=True)

    # 检查输入图像
    input_image = work_dir / "show.png"
    if not input_image.exists():
        print(f"错误: 输入图像不存在 - {input_image}")
        print("请确保 show.png 文件存在")

        # 创建一个示例图像用于测试
        print("创建示例图像用于演示...")
        create_example_image(str(input_image))

    print(f"输入图像: {input_image}")

    # 输出文件
    output_image = work_dir / "out.png"
    detailed_output = work_dir / "out_detailed.png"

    # ============ 7.1 加载模型 ============
    print("\n1. 加载YOLOv8模型...")
    model = load_yolov8_model()

    # ============ 7.2 微调模型（可选） ============
    print("\n2. 模型微调阶段...")
    best_model_path = train_bike_detector(model)

    if best_model_path and os.path.exists(best_model_path):
        print(f"加载微调后的最佳模型: {best_model_path}")
        model = YOLO(best_model_path)
    else:
        print("使用预训练模型进行检测")

    # ============ 7.3 进行检测 ============
    print("\n3. 检测共享单车...")

    # 调整检测参数以获得更好的结果
    detection_params = {
        'confidence_threshold': 0.25,  # 置信度阈值
        'iou_threshold': 0.45,  # IoU阈值
    }

    results, boxes, scores, class_ids = detect_bikes_yolo(
        model,
        str(input_image),
        **detection_params
    )

    # ============ 7.4 可视化结果 ============
    print("\n4. 生成检测结果...")

    # 方法1: 使用YOLOv8自带的可视化
    print("生成标准检测结果...")
    success1 = visualize_yolo_results(results, str(output_image))

    # 方法2: 生成详细的可视化
    print("生成详细检测结果...")
    success2 = create_detailed_visualization(
        str(input_image),
        boxes,
        scores,
        str(detailed_output)
    )

    # ============ 7.5 输出检测报告 ============
    print("\n5. 生成检测报告...")

    if boxes and len(boxes) > 0:
        # 保存文本结果
        txt_output = work_dir / "detection_report.txt"
        with open(txt_output, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("共享单车检测报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"检测时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"输入图像: {input_image}\n")
            f.write(f"检测模型: YOLOv8n\n")
            f.write(f"检测数量: {len(boxes)} 辆共享单车\n\n")

            f.write("检测参数:\n")
            f.write(f"  置信度阈值: {detection_params['confidence_threshold']}\n")
            f.write(f"  IoU阈值: {detection_params['iou_threshold']}\n\n")

            f.write("详细检测结果:\n")
            f.write("-" * 50 + "\n")

            for i, (box, score) in enumerate(zip(boxes, scores)):
                x_min, y_min, x_max, y_max = box
                width = x_max - x_min
                height = y_max - y_min
                center_x = (x_min + x_max) / 2
                center_y = (y_min + y_max) / 2

                f.write(f"\n共享单车 #{i + 1}:\n")
                f.write(f"  置信度: {score:.4f}\n")
                f.write(f"  边界框: [{x_min:.1f}, {y_min:.1f}, {x_max:.1f}, {y_max:.1f}]\n")
                f.write(f"  尺寸: {width:.1f} × {height:.1f} 像素\n")
                f.write(f"  中心坐标: ({center_x:.1f}, {center_y:.1f})\n")
                f.write(f"  相对位置: ")

                # 添加相对位置描述
                if center_x < 320:
                    f.write("左侧 ")
                elif center_x < 640:
                    f.write("中间 ")
                else:
                    f.write("右侧 ")

                if center_y < 240:
                    f.write("上部")
                elif center_y < 480:
                    f.write("中部")
                else:
                    f.write("下部")

                f.write("\n")

        print(f"✓ 检测报告已保存: {txt_output}")

        # 输出到控制台
        print("\n" + "=" * 50)
        print("检测结果总结")
        print("=" * 50)
        print(f"检测到 {len(boxes)} 辆共享单车")
        print("\n位置信息:")

        for i, (box, score) in enumerate(zip(boxes, scores)):
            x_min, y_min, x_max, y_max = box
            width = x_max - x_min
            height = y_max - y_min
            center_x = int((x_min + x_max) / 2)
            center_y = int((y_min + y_max) / 2)

            print(f"\n自行车 {i + 1}:")
            print(f"  置信度: {score:.3f}")
            print(f"  边界框: [x1={int(x_min)}, y1={int(y_min)}, x2={int(x_max)}, y2={int(y_max)}]")
            print(f"  尺寸: {int(width)} × {int(height)} 像素")
            print(f"  中心点: ({center_x}, {center_y})")

            # 输出共享单车位置0
            print(f"  共享单车位置: 坐标({center_x}, {center_y}), 大小{int(width)}×{int(height)}")
    else:
        print("未检测到共享单车")

        # 保存空的检测报告
        txt_output = work_dir / "detection_report.txt"
        with open(txt_output, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("共享单车检测报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"检测时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"输入图像: {input_image}\n")
            f.write("检测结果: 未检测到共享单车\n")
            f.write("建议: 尝试调整检测参数或检查图像质量\n")

        print(f"✓ 检测报告已保存: {txt_output}")

    # ============ 7.6 保存最佳模型权重 ============
    print("\n6. 保存模型权重...")

    # 如果有微调过的模型，保存最佳权重
    if best_model_path and os.path.exists(best_model_path):
        best_weights_dest = work_dir / "best_bike_detector.pt"

        try:
            import shutil
            shutil.copy2(best_model_path, best_weights_dest)
            print(f"✓ 最佳模型权重已保存: {best_weights_dest}")
        except Exception as e:
            print(f"保存权重失败: {e}")
    else:
        # 保存预训练模型
        try:
            model_path = work_dir / "yolov8n_bike.pt"
            model.save(model_path)
            print(f"✓ 模型已保存: {model_path}")
        except Exception as e:
            print(f"保存模型失败: {e}")

    # ============ 7.7 项目总结 ============
    print("\n" + "=" * 60)
    print("项目完成总结")
    print("=" * 60)

    summary = {
        "项目名称": "共享单车目标检测 (YOLOv8)",
        "完成时间": time.strftime("%Y-%m-%d %H:%M:%S"),
        "输入图像": str(input_image),
        "输出图像": [
            str(output_image),
            str(detailed_output) if os.path.exists(detailed_output) else "未生成"
        ],
        "检测数量": len(boxes) if boxes else 0,
        "使用模型": "YOLOv8n (COCO预训练)",
        "设备": device,
        "检测置信度阈值": detection_params['confidence_threshold'],
        "状态": "成功完成"
    }

    print("\n项目详情:")
    print("-" * 40)
    for key, value in summary.items():
        if isinstance(value, list):
            print(f"{key}:")
            for item in value:
                print(f"  - {item}")
        else:
            print(f"{key}: {value}")

    # 保存JSON总结
    json_summary = work_dir / "project_summary.json"
    with open(json_summary, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n✓ 项目总结已保存: {json_summary}")

    print("\n" + "=" * 60)
    print("输出文件列表:")
    print("=" * 60)
    print(f"1. 检测结果图像: {output_image}")
    if os.path.exists(detailed_output):
        print(f"2. 详细检测结果: {detailed_output}")
    print(f"3. 检测报告: {work_dir / 'detection_report.txt'}")
    print(f"4. 项目总结: {json_summary}")

    print("\n✓ 项目完成！")


def create_example_image(image_path):
    """创建示例图像（如果输入图像不存在）"""
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255

    # 添加背景
    cv2.rectangle(img, (0, 0), (640, 480), (200, 200, 180), -1)  # 背景

    # 添加道路
    cv2.rectangle(img, (0, 320), (640, 480), (100, 100, 100), -1)  # 道路

    # 添加几辆共享单车
    bike_positions = [
        (100, 200, "哈啰"),
        (300, 180, "美团"),
        (450, 220, "青桔")
    ]

    for x, y, brand in bike_positions:
        # 自行车主体
        cv2.rectangle(img, (x, y), (x + 120, y + 80), (0, 0, 255), 2)

        # 车轮
        cv2.circle(img, (x + 30, y + 80), 15, (0, 0, 0), -1)
        cv2.circle(img, (x + 90, y + 80), 15, (0, 0, 0), -1)

        # 品牌文字
        cv2.putText(img, brand, (x + 10, y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imwrite(image_path, img)
    print(f"示例图像已创建: {image_path}")


# ============ 8. 运行程序 ============
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n程序运行出错: {e}")
        import traceback

        traceback.print_exc()