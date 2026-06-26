"""
数据集可视化与验证工具
用于检查生成的数据集质量、查看标注、统计分布等
独立运行（不需要Blender环境）
"""

import os
import sys
import json
import argparse
import random

# 将项目根目录加入路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def visualize_dataset(dataset_dir, num_samples=6):
    """
    可视化数据集样本：显示图像及其标注框
    
    Args:
        dataset_dir: 数据集根目录
        num_samples: 显示的样本数量
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from PIL import Image
    except ImportError:
        print("[错误] 需要安装 matplotlib 和 Pillow:")
        print("  pip install matplotlib Pillow")
        return

    images_dir = os.path.join(dataset_dir, "images")
    annotations_file = os.path.join(dataset_dir, "annotations", "instances_train.json")
    
    if not os.path.exists(images_dir):
        print(f"[错误] 图像目录不存在: {images_dir}")
        return
    
    if not os.path.exists(annotations_file):
        print(f"[警告] 标注文件不存在，仅显示图像: {annotations_file}")
        annotations = {}
    else:
        with open(annotations_file, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        # 按image_id组织标注
        annotations = {}
        for ann in coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id not in annotations:
                annotations[img_id] = []
            annotations[img_id].append(ann)
    
    # 获取图像列表
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.png')]
    
    if len(image_files) == 0:
        print("[错误] 没有找到图像文件")
        return
    
    # 随机抽样
    samples = random.sample(image_files, min(num_samples, len(image_files)))
    
    # 类别颜色映射
    category_colors = {
        1: (0, 1, 0, 0.3),     # rock - 绿色
        2: (0, 0, 1, 0.3),     # rock_tiny - 蓝色
        3: (1, 0.5, 0, 0.3),   # rock_small - 橙色
        4: (1, 0, 0, 0.3),     # rock_medium - 红色
        5: (0.8, 0, 0.8, 0.3), # rock_large - 紫色
    }
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, img_name in enumerate(samples):
        ax = axes[idx]
        
        img_path = os.path.join(images_dir, img_name)
        img = Image.open(img_path)
        ax.imshow(img)
        
        image_id = img_name.replace('.png', '')
        
        # 绘制边界框
        if image_id in annotations:
            for ann in annotations[image_id]:
                x, y, w, h = ann["bbox"]
                cat_id = ann["category_id"]
                color = category_colors.get(cat_id, (0, 1, 0, 0.3))
                
                rect = patches.Rectangle(
                    (x, y), w, h,
                    linewidth=2,
                    edgecolor=color[:3],
                    facecolor=color,
                    label=ann.get("category_name", f"cat_{cat_id}")
                )
                ax.add_patch(rect)
                
                # 添加标签
                attrs = ann.get("attributes", {})
                size_label = attrs.get("size_label", "")
                size_m = attrs.get("size_meters", 0)
                label_text = f"{attrs.get('rock_type', '?')} | {size_m*100:.1f}cm"
                
                ax.text(x, y - 5, label_text, fontsize=7,
                       color='white', backgroundcolor=color[:3],
                       bbox=dict(boxstyle='round,pad=0.2', facecolor=color[:3], alpha=0.8))
        
        ax.set_title(f"Image: {image_id}\nRocks: {len(annotations.get(image_id, []))}", fontsize=10)
        ax.axis('off')
    
    # 隐藏多余的子图
    for idx in range(len(samples), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle("石头颗粒物数据集样本预览\nRock Particle Dataset Samples", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_plot = os.path.join(dataset_dir, "dataset_preview.png")
    plt.savefig(output_plot, dpi=150, bbox_inches='tight')
    print(f"\n[OK] 样本预览已保存: {output_plot}")
    plt.show()


def show_statistics(dataset_dir):
    """显示数据集详细统计信息"""
    report_path = os.path.join(dataset_dir, "annotations", "dataset_report.json")
    
    if not os.path.exists(report_path):
        print("[错误] 未找到数据集报告文件。请先生成数据集。")
        return
    
    with open(report_path, 'r', encoding='utf-8') as f:
        report = json.load(f)
    
    summary = report.get("summary", {})
    splits = report.get("splits", {})
    cat_dist = report.get("category_distribution", {})
    size_dist = report.get("size_category_distribution", {})
    size_stats = report.get("size_statistics", {})
    
    print("\n" + "=" * 70)
    print("           石头颗粒物合成数据集 - 统计报告")
    print("           Rock Particle Synthetic Dataset - Statistics")
    print("=" * 70)
    
    print(f"\n【基本信息】")
    print(f"  总图像数:       {summary.get('total_images', 0)}")
    print(f"  总标注数:       {summary.get('total_annotations', 0)}")
    print(f"  平均每图标注:   {summary.get('avg_annotations_per_image', 0):.2f}")
    print(f"  生成时间:       {summary.get('generation_time', 'N/A')}")
    
    print(f"\n【数据集划分】")
    for split_name, split_info in splits.items():
        print(f"  {split_name:8s}:  {split_info['num_images']:4d} 图像, "
              f"{split_info['num_annotations']:5d} 标注")
    
    print(f"\n【类别分布】(COCO Categories)")
    for cat_name, count in sorted(cat_dist.items()):
        total = max(summary.get('total_annotations', 1), 1)
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"  {cat_name:15s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    print(f"\n【粒径分布】(Size Categories)")
    size_labels = {
        "tiny": "微粒 (<2cm)",
        "small": "小颗粒 (2-5cm)",
        "medium": "中颗粒 (5-10cm)",
        "large": "大颗粒 (>10cm)",
    }
    for size_cat, count in sorted(size_dist.items()):
        total = max(sum(size_dist.values()), 1)
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        label = size_labels.get(size_cat, size_cat)
        print(f"  {label:18s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    print(f"\n【粒径统计】(物理尺寸)")
    print(f"  最小粒径:      {size_stats.get('min_meters', 0)*100:.2f} cm")
    print(f"  最大粒径:      {size_stats.get('max_meters', 0)*100:.2f} cm")
    print(f"  平均粒径:      {size_stats.get('avg_meters', 0)*100:.2f} cm")
    
    print("\n" + "=" * 70)


def plot_distribution_charts(dataset_dir):
    """绘制分布图表"""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[错误] 需要 matplotlib 和 numpy")
        return
    
    report_path = os.path.join(dataset_dir, "annotations", "dataset_report.json")
    if not os.path.exists(report_path):
        print("[错误] 未找到报告文件")
        return
    
    with open(report_path, 'r', encoding='utf-8') as f:
        report = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 类别分布饼图
    ax1 = axes[0][0]
    cat_dist = report.get("category_distribution", {})
    if cat_dist:
        labels = list(cat_dist.keys())
        sizes = list(cat_dist.values())
        colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c', '#9b59b6']
        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors[:len(labels)])
        ax1.set_title("类别分布 (Category Distribution)")
    
    # 2. 粒径分布柱状图
    ax2 = axes[0][1]
    size_dist = report.get("size_category_distribution", {})
    if size_dist:
        size_order = ["tiny", "small", "medium", "large"]
        size_labels_cn = ["微粒\n(<2cm)", "小颗粒\n(2-5cm)", "中颗粒\n(5-10cm)", "大颗粒\n(>10cm)"]
        counts = [size_dist.get(k, 0) for k in size_order]
        bars = ax2.bar(size_labels_cn, counts, color=['#3498db', '#e67e22', '#e74c3c', '#9b59b6'])
        ax2.set_title("粒径分布 (Size Distribution)")
        ax2.set_ylabel("数量")
        for bar, count in zip(bars, counts):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontsize=10)
    
    # 3. 数据集划分
    ax3 = axes[1][0]
    splits = report.get("splits", {})
    if splits:
        split_names = list(splits.keys())
        split_counts = [splits[s]["num_images"] for s in split_names]
        colors_split = ['#27ae60', '#f39c12', '#c0392b']
        wedges, texts, autotexts = ax3.pie(split_counts, labels=split_names,
                                           autopct='%1.1f%%', colors=colors_split)
        ax3.set_title("数据集划分 (Dataset Split)")
    
    # 4. 每图标注数量分布
    ax4 = axes[1][1]
    # 从COCO JSON获取每图的标注数
    ann_file = os.path.join(dataset_dir, "annotations", "instances_train.json")
    if os.path.exists(ann_file):
        with open(ann_file, 'r', encoding='utf-8') as f:
            coco = json.load(f)
        anns_per_img = {}
        for ann in coco.get("annotations", []):
            img_id = ann["image_id"]
            anns_per_img[img_id] = anns_per_img.get(img_id, 0) + 1
        
        counts_list = list(anns_per_img.values())
        ax4.hist(counts_list, bins=20, color='#3498db', edgecolor='white', alpha=0.8)
        ax4.axvline(np.mean(counts_list), color='red', linestyle='--',
                   label=f'平均: {np.mean(counts_list):.1f}')
        ax4.set_xlabel("每图石头数量")
        ax4.set_ylabel("图像数量")
        ax4.set_title("每图目标数量分布 (Objects per Image)")
        ax4.legend()
    
    plt.suptitle("石头颗粒物数据集统计分析\nDataset Statistical Analysis", 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    chart_path = os.path.join(dataset_dir, "distribution_charts.png")
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] 分布图表已保存: {chart_path}")
    plt.show()


def check_coco_format(dataset_dir):
    """验证COCO格式标注文件的正确性"""
    from collections import defaultdict
    
    print("\n[COCO格式验证]")
    
    annotations_dir = os.path.join(dataset_dir, "annotations")
    required_files = [
        "instances_train.json",
        "instances_val.json",
        "instances_test.json",
        "dataset_report.json"
    ]
    
    all_valid = True
    
    for filename in required_files:
        filepath = os.path.join(annotations_dir, filename)
        status = "[OK]" if os.path.exists(filepath) else "[MISSING]"
        print(f"  {status} {filename}")
        
        if os.path.exists(filepath) and filename.startswith("instances_"):
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            errors = []
            
            # 检查必需字段
            for field in ["info", "images", "annotations", "categories"]:
                if field not in data:
                    errors.append(f"缺少字段: {field}")
            
            # 检查images
            if "images" in data:
                img_ids = set()
                for img in data["images"]:
                    for img_field in ["id", "file_name", "width", "height"]:
                        if img_field not in img:
                            errors.append(f"图像缺少{img_field}: {img.get('id', '?')}")
                    img_ids.add(img["id"])
            
            # 检查annotations
            if "annotations" in data:
                ann_ids = set()
                orphan_anns = 0
                
                for ann in data["annotations"]:
                    for ann_field in ["id", "image_id", "category_id", "bbox"]:
                        if ann_field not in ann:
                            errors.append(f"标注缺少{ann_field}: id={ann.get('id', '?')}")
                    
                    # 检查bbox格式 [x, y, w, h]
                    bbox = ann.get("bbox", [])
                    if len(bbox) != 4 or any(not isinstance(v, (int, float)) for v in bbox):
                        errors.append(f"bbox格式错误: {bbox}")
                    
                    ann_ids.add(ann["id"])
                    
                    # 孤儿标注检测
                    if ann.get("image_id") not in img_ids:
                        orphan_anns += 1
                
                if orphan_anns > 0:
                    errors.append(f"发现 {orphan_anns} 个孤儿标注（引用不存在的图像）")
            
            # 检查ID唯一性
            if len(ann_ids) != len(data.get("annotations", [])):
                errors.append("标注ID存在重复！")
            
            if errors:
                all_valid = False
                print(f"    发现 {len(errors)} 个问题:")
                for err in errors[:10]:
                    print(f"      ✗ {err}")
            else:
                print(f"    格式验证通过 ({len(data.get('images', 0))} 图像, "
                      f"{len(data.get('annotations', 0))} 标注)")
    
    # 检查图像文件完整性
    print("\n  [图像文件检查]")
    train_images_dir = os.path.join(dataset_dir, "train", "images")
    if os.path.exists(train_images_dir):
        train_imgs = len([f for f in os.listdir(train_images_dir) if f.endswith('.png')])
        print(f"    训练集图像: {train_imgs} 张")
    
    val_images_dir = os.path.join(dataset_dir, "val", "images")
    if os.path.exists(val_images_dir):
        val_imgs = len([f for f in os.listdir(val_images_dir) if f.endswith('.png')])
        print(f"    验证集图像: {val_imgs} 张")
    
    test_images_dir = os.path.join(dataset_dir, "test", "images")
    if os.path.exists(test_images_dir):
        test_imgs = len([f for f in os.listdir(test_images_dir) if f.endswith('.png')])
        print(f"    测试集图像: {test_imgs} 张")
    
    if all_valid:
        print("\n[通过] COCO格式验证全部通过！")
    else:
        print("\n[警告] 存在一些问题，请检查上述错误信息")
    
    return all_valid


def main():
    parser = argparse.ArgumentParser(description="数据集可视化与验证工具")
    parser.add_argument("--dataset_dir", "-d", default=None,
                       help="数据集目录 (默认: ./dataset)")
    parser.add_argument("--visualize", "-v", action="store_true",
                       help="可视化数据集样本")
    parser.add_argument("--statistics", "-s", action="store_true",
                       help="显示统计信息")
    parser.add_argument("--charts", "-c", action="store_true",
                       help="绘制分布图表")
    parser.add_argument("--validate", action="store_true",
                       help="验证COCO格式")
    parser.add_argument("--samples", type=int, default=6,
                       help="可视化时显示的样本数量")
    parser.add_argument("--all", action="store_true",
                       help="执行所有检查")
    
    args = parser.parse_args()
    
    dataset_dir = args.dataset_dir or os.path.join(SCRIPT_DIR, "dataset")
    
    if args.all:
        args.visualize = True
        args.statistics = True
        args.charts = True
        args.validate = True
    
    if not any([args.visualize, args.statistics, args.charts, args.validate]):
        args.all = True
        args.visualize = True
        args.statistics = True
        args.charts = True
        args.validate = True
    
    if args.statistics:
        show_statistics(dataset_dir)
    
    if args.visualize:
        visualize_dataset(dataset_dir, args.samples)
    
    if args.charts:
        plot_distribution_charts(dataset_dir)
    
    if args.validate:
        check_coco_format(dataset_dir)


if __name__ == "__main__":
    main()
