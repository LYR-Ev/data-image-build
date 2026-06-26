"""
石头颗粒物合成数据集 - 主生成脚本
在Blender环境中运行，执行完整的数据集生成流程

使用方法:
    blender --background --python generate.py [--num_images 1000] [--engine EEVEE]
"""

import os
import sys
import argparse
import logging
import time
import json
from datetime import datetime

# 将项目根目录添加到路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# 导入配置（始终可用）
from config import (
    RENDER_CONFIG, ROCK_CONFIG, SCENE_CONFIG,
    DATASET_SPLIT, COCO_CONFIG, ADVANCED_CONFIG, OUTPUT_DIR, OLLAMA_CONFIG
)

# Blender相关导入（仅Blender环境可用）
try:
    import bpy
    BLENDER_AVAILABLE = True
except ImportError:
    BLENDER_AVAILABLE = False
    print("[INFO] 非Blender环境，部分功能受限")

# 项目模块导入
from rock_generator import RockGenerator, create_rock_collection
from scene_builder import SceneBuilder
from randomizer import RandomizerEngine, DistributionController, validate_scene_quality
from renderer import Renderer, MaskCombiner
from coco_exporter import COCOExporter, YOLOExporter, generate_dataset_summary


def setup_logging(level="INFO"):
    """配置日志系统"""
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(OUTPUT_DIR, "generation.log"), mode='a', encoding='utf-8'),
        ]
    )


class DatasetGenerator:
    """
    数据集生成器主类
    协调所有模块完成数据集的批量生成
    """

    def __init__(self, args):
        self.args = args
        self.num_images = args.num_images or DATASET_SPLIT["total_images"]
        self.render_engine = args.engine or RENDER_CONFIG["render_engine"]
        self.logger = logging.getLogger(__name__)

        # 初始化各组件
        self.rock_generator = None
        self.scene_builder = None
        self.randomizer = None
        self.distribution = None
        self.renderer = None
        self.coco_exporter = None
        self.mask_combiner = None
        self.yolo_exporter = None

        # 统计
        self.start_time = None
        self.results = []
        self.errors = []

    def initialize(self):
        """初始化所有生成器组件"""
        self.logger.info("=" * 60)
        self.logger.info("石头颗粒物合成数据集生成器初始化")
        self.logger.info("=" * 60)

        # 创建输出目录
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "masks"), exist_ok=True)

        if BLENDER_AVAILABLE:
            # 初始化Blender组件
            self.rock_generator = RockGenerator(ROCK_CONFIG)
            self.scene_builder = SceneBuilder(SCENE_CONFIG)
            self.randomizer = RandomizerEngine(ROCK_CONFIG, SCENE_CONFIG)
            self.distribution = DistributionController(self.num_images, ROCK_CONFIG)

            # 配置渲染器
            render_cfg = dict(RENDER_CONFIG)
            render_cfg["render_engine"] = self.render_engine
            self.renderer = Renderer(render_cfg, OUTPUT_DIR)

            if ADVANCED_CONFIG.get("generate_segmentation_masks", True):
                self.mask_combiner = MaskCombiner(OUTPUT_DIR)

            # 初始化导出器
            self.coco_exporter = COCOExporter(COCO_CONFIG, OUTPUT_DIR)
            self.yolo_exporter = YOLOExporter(COCO_CONFIG["categories"], OUTPUT_DIR)

            # 设置随机种子
            seed = ADVANCED_CONFIG.get("seed")
            if seed is not None:
                self.randomizer.set_seed(seed)
                self.logger.info(f"随机种子已设置: {seed}")

        self.logger.info(f"目标图像数量: {self.num_images}")
        self.logger.info(f"渲染引擎: {self.render_engine}")
        self.logger.info(f"输出目录: {OUTPUT_DIR}")

    def generate_single_image(self, image_index):
        """
        生成单张图像及其标注

        Args:
            image_index: 当前图像索引 (0-based)

        Returns:
            dict: 渲染结果或None（失败时）
        """
        image_id = f"{image_index:06d}"
        self.logger.info(f"\n{'='*50}")
        self.logger.info(f"正在生成图像 [{image_index + 1}/{self.num_images}]: {image_id}")
        self.logger.info(f"{'='*50}")

        try:
            # === 步骤1: 清理并重建场景 ===
            scene_components = self.scene_builder.setup_scene()
            camera = scene_components["camera"]
            ground = scene_components["ground"]

            # === 步骤2: 获取随机化放置参数 ===
            placements = self.randomizer.generate_rock_placements(
                scene_bounds=SCENE_CONFIG["ground_size"] / 2,
                overlap_factor=ADVANCED_CONFIG.get("collision_overlap_factor", 0.3)
            )

            # === 步骤3: 在场景中创建石头 ===
            rocks_meta = []
            for placement in placements:
                try:
                    obj, meta = self.rock_generator.create_rock(
                        rock_type=placement["type"],
                        location=placement["location"],
                        size=placement["size"],
                        rotation=placement["rotation"],
                    )
                    # 更新元数据中的粒径分类
                    meta["size_category"] = placement["size_category"]
                    rocks_meta.append((obj, meta))
                except Exception as e:
                    self.logger.warning(f"创建石头失败: {e}")
                    continue

            if len(rocks_meta) == 0:
                self.logger.warning(f"图像 {image_id}: 没有成功创建任何石头")
                return None

            # 场景质量验证
            quality = validate_scene_quality([obj for obj, _ in rocks_meta])
            for w in quality["warnings"]:
                self.logger.warning(f"质量警告: {w}")

            # === 步骤4: 应用场景变化 ===
            self.scene_builder.randomize_scene_variation()

            # === 步骤5: 渲染并提取标注 ===
            render_result = self.renderer.render_and_annotate(
                image_id=image_id,
                rock_objects_metadata=rocks_meta,
                camera=camera,
            )

            # === 步骤6: 合并分割掩码 ===
            if self.mask_combiner and render_result.get("mask_paths"):
                combined_path = self.mask_combiner.combine_masks_for_image(
                    image_id=image_id,
                    mask_info_list=render_result["mask_paths"],
                    img_w=self.renderer.config["image_width"],
                    img_h=self.renderer.config["image_height"],
                )
                render_result["combined_mask_path"] = combined_path

            # === 步骤7: 添加到导出器 ===
            self.coco_exporter.add_render_result(render_result)

            # 更新分布统计
            self.distribution.update_statistics([m for _, m in rocks_meta])

            # 定期输出进度
            if (image_index + 1) % 10 == 0:
                stats = self.distribution.get_statistics_summary()
                self.logger.info(f"进度: {image_index+1}/{self.num_images}, "
                           f"总石头数: {stats['total_rocks']}, "
                           f"平均每图: {stats.get('avg_rocks_per_image', 0):.1f}")

            return render_result

        except Exception as e:
            self.logger.error(f"图像 {image_id} 生成失败: {e}", exc_info=True)
            self.errors.append({"image_id": image_id, "error": str(e)})
            return None

    def run(self):
        """
        执行完整的批量生成流程
        """
        self.start_time = time.time()

        # 初始化
        self.initialize()

        if not BLENDER_AVAILABLE:
            self.logger.error("必须在 Blender 环境中运行此脚本！")
            self.logger.error("请使用: blender --background --python generate.py")
            return False

        self.logger.info("\n开始批量生成...")
        self.logger.info("-" * 60)

        success_count = 0

        for i in range(self.num_images):
            result = self.generate_single_image(i)
            if result is not None:
                self.results.append(result)
                success_count += 1

            # 定期保存中间结果（防止崩溃丢失数据）
            if (i + 1) % ADVANCED_CONFIG.get("batch_size", 10) == 0:
                self._save_intermediate_checkpoint(i + 1)

        # 完成后处理
        elapsed = time.time() - self.start_time

        self.logger.info("\n" + "=" * 60)
        self.logger.info("生成完成！开始导出数据集...")
        self.logger.info("=" * 60)

        # 导出COCO格式
        export_results = self.coco_exporter.export_all()

        # 导出YOLO格式
        for split_name in ["train", "val", "test"]:
            coco_path = export_results[split_name]["json_path"]
            if os.path.exists(coco_path):
                self.yolo_exporter.convert_from_coco(coco_path, split_name)

        # 生成最终报告和摘要
        summary_path = generate_dataset_summary(OUTPUT_DIR)

        # 保存生成配置记录
        self._save_generation_config()

        # 最终统计
        total_anns = sum(r["num_annotations"] for r in export_results.values())
        self.logger.info(f"\n最终统计:")
        self.logger.info(f"  成功生成: {success_count}/{self.num_images} 张图像")
        self.logger.info(f"  失败数量: {len(self.errors)} 张")
        self.logger.info(f"  总标注数: {total_anns}")
        self.logger.info(f"  总耗时: {elapsed:.1f}秒 ({elapsed/60:.1f}分钟)")
        if success_count > 0:
            self.logger.info(f"  平均速度: {elapsed/success_count:.2f}秒/张")

        # 输出分布统计
        final_stats = self.distribution.get_statistics_summary()
        self.logger.info(f"\n粒径分布统计:")
        for cat_name, count in final_stats.get("by_size", {}).items():
            pct = count / max(final_stats.get("total_rocks", 1), 1) * 100
            self.logger.info(f"  {cat_name}: {count} ({pct:.1f}%)")

        if self.errors:
            self.logger.warning(f"\n失败的图像:")
            for err in self.errors[:10]:
                self.logger.warning(f"  {err['image_id']}: {err['error']}")

        return True

    def _save_intermediate_checkpoint(self, completed_count):
        """保存中间检查点"""
        checkpoint = {
            "completed_images": completed_count,
            "target_images": self.num_images,
            "timestamp": datetime.now().isoformat(),
            "distribution_stats": self.distribution.get_statistics_summary(),
        }
        ckpt_path = os.path.join(OUTPUT_DIR, ".checkpoint.json")
        with open(ckpt_path, 'w') as f:
            json.dump(checkpoint, f, indent=2)

    def _save_generation_config(self):
        """保存本次生成的配置记录"""
        config_record = {
            "render_config": RENDER_CONFIG,
            "rock_config": {
                "rocks_per_image": ROCK_CONFIG["rocks_per_image"],
                "rock_types": list(ROCK_CONFIG["rock_types"].keys()),
                "size_categories": ROCK_CONFIG["size_categories"],
            },
            "dataset_split": DATASET_SPLIT,
            "actual_generated": len(self.results),
            "generation_time": datetime.now().isoformat(),
            "render_engine": self.render_engine,
        }
        config_path = os.path.join(OUTPUT_DIR, "generation_config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_record, f, indent=2, ensure_ascii=False)


def main():
    """主入口函数"""
    # ---- 过滤Blender自身参数 ----
    # Blender --background --python script.py [our_args...]
    # sys.argv 会包含 blender的参数, 需要只保留我们脚本自己的参数
    BLENDER_ARGS = {
        '--background', '-b',
        '--python', '-P',
        '--python-text', '--python-expr', '--python-console',
        '--python-exit-code', '--python-use-system-env', '--python-use-user-env',
        '--enable-autoexec', '-y', '--disable-autoexec', '-Y',
        '--render-anim', '-a',
        '--scene', '-S',
        '--render-frame', '-f',
        '--frame-start', '-s',
        '--frame-end', '-e',
        '--frame-jump', '-j',
        '--render-output', '-o',
        '--render-format', '-F',
        '--use-extension', '-x',
        '--engine', '-E',
        '--threads', '-t',
        '--log', '--log-level', '--log-show-memory', '--log-show-source',
        '--log-show-backtrace', '--log-file', '--log-list-categories',
        '--cycles-device', '--cycles-print-stats',
        '--debug', '-d', '--quiet', '-q', '--verbose',
        '--window-border', '-w', '--window-maximized', '-M',
        '--window-fullscreen', '-W', '--window-geometry', '-p',
        '--start-console', '--con', '--no-native-pixels',
        '--no-window-frame', '--no-window-focus',
        '--gpu-backend', '--gpu-vsync', '--gpu-compilation-subprocesses',
        '--profile-gpu',
        '--addons', '--app-template',
        '--open-last', '--factory-startup',
        '--enable-event-simulate',
        '--env-system-datafiles', '--env-system-scripts',
        '--env-system-extensions', '--env-system-python',
        '--noaudio', '--setaudio',
        '--command', '-c',
        '--help', '-h', '/?', '--version', '-v',
        '--register', '--register-allusers', '--unregister',
        '--online-mode', '--offline-mode',
        '--disable-depsgraph-on-file-load',
        '--disable-liboverride-auto-resync',
        '--qos',
        '--',  # 参数分隔符
    }

    # 找到脚本自身路径之后的所有参数
    script_path = os.path.abspath(__file__)
    our_argv = []
    found_script = False
    for arg in sys.argv:
        if os.path.abspath(arg) == script_path:
            found_script = True
            continue
        if found_script and arg != '--':
            our_argv.append(arg)

    # 如果没找到脚本路径(比如直接python运行), 则过滤掉已知blender参数
    if not found_script:
        our_argv = []
        for arg in sys.argv[1:]:  # 跳过 argv[0]
            if arg not in BLENDER_ARGS:
                our_argv.append(arg)
            elif arg in ('--engine', '-E', '--log-level', '--log',
                         '--frame-start', '-s', '--frame-end', '-e',
                         '--render-frame', '-f', '--render-output', '-o',
                         '--threads', '-t', '--samples'):
                # 这些参数后面有值, 跳过值但不跳过参数本身(因为我们的argparse也用这些名)
                # 实际上我们的参数名和blender不同的只有 --engine, 其他都不同
                pass

    # 替换sys.argv用于argparse
    sys.argv = [sys.argv[0]] + our_argv

    parser = argparse.ArgumentParser(
        description="石头颗粒物合成数据集生成器 - 堰塞坝预警系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认配置生成1000张图像 (EEVEE引擎, 快速)
  blender -b -P generate.py

  # 自定义参数
  blender -b -P generate.py --num_images 500 --engine CYCLES

  # 高质量模式 (Cycles引擎, 更多采样)
  blender -b -P generate.py --engine CYCLES --samples 128

  # 小规模测试 (快速验证流程)
  blender -b -P generate.py --num_images 10
        """
    )
    parser.add_argument(
        "--num_images", type=int, default=None,
        help=f"要生成的图像数量 (默认: {DATASET_SPLIT['total_images']})"
    )
    parser.add_argument(
        "--engine", choices=["EEVEE", "CYCLES"], default=None,
        help="渲染引擎: EEVEE(快速) 或 CYCLES(高质量)"
    )
    parser.add_argument(
        "--samples", type=int, default=None,
        help="Cycles渲染采样数 (仅CYCLES引擎)"
    )
    parser.add_argument(
        "--log_level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="随机种子 (用于可复现性)"
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="启用Ollama/Qwen数据质量验证"
    )

    args = parser.parse_args()

    # 设置日志
    setup_logging(args.log_level)

    # 覆盖配置
    if args.samples:
        RENDER_CONFIG["cycles_samples"] = args.samples
    if args.seed:
        ADVANCED_CONFIG["seed"] = args.seed

    # 运行生成器
    generator = DatasetGenerator(args)
    success = generator.run()

    # 可选：Ollama质量验证
    if success and args.validate and OLLAMA_CONFIG.get("enabled"):
        from ollama_validator import OllamaValidator
        validator = OllamaValidator(OLLAMA_CONFIG)
        validator.run_validation(OUTPUT_DIR)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
