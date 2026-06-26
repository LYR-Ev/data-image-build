"""
Ollama/Qwen 数据质量验证模块
使用本地大模型对生成的数据集进行质量评估和改进建议
"""

import os
import json
import logging
import base64
from datetime import datetime

logger = logging.getLogger(__name__)


class OllamaValidator:
    """
    基于Ollama本地LLM的数据集质量验证器
    
    功能：
    1. 定期抽样评估生成图像的质量
    2. 分析标注分布的合理性
    3. 提供数据增强建议
    """

    def __init__(self, config):
        """
        Args:
            config: OLLAMA_CONFIG 配置字典
        """
        self.config = config
        self.base_url = config["base_url"]
        self.model = config["model"]
        self.validation_interval = config.get("validation_interval", 50)
        self.prompt_template = config.get("prompt_template", "")
        
        # 验证结果记录
        self.validation_history = []

    def _call_ollama(self, prompt, image_path=None):
        """
        调用Ollama API
        
        Args:
            prompt: 文本提示词
            image_path: 可选图像路径（用于多模态分析）
            
        Returns:
            str: 模型响应文本
        """
        try:
            import requests
            
            url = f"{self.base_url}/api/generate"
            
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "num_predict": 2048,
                }
            }

            # 如果有图像，进行Base64编码
            if image_path and os.path.exists(image_path):
                with open(image_path, 'rb') as f:
                    image_b64 = base64.b64encode(f.read()).decode('utf-8')
                payload["images"] = [image_b64]

            logger.info(f"调用 Ollama API: {self.model} (图像: {'是' if image_path else '否'})")
            
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")

        except ImportError:
            logger.error("requests 库未安装，请运行: pip install requests")
            return None
        except Exception as e:
            logger.error(f"Ollama API 调用失败: {e}")
            return None

    def _check_ollama_available(self):
        """检查Ollama服务是否可用"""
        try:
            import requests
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m["name"] for m in models]
                logger.info(f"Ollama 服务可用，已安装模型: {model_names}")
                
                if self.model in model_names or any(self.model.split(":")[0] in m for m in model_names):
                    return True
                else:
                    logger.warning(f"模型 {self.model} 未找到。可用的模型: {model_names}")
                    logger.info(f"请运行: ollama pull {self.model}")
                    return False
            return False
        except Exception as e:
            logger.warning(f"无法连接到 Ollama 服务 ({self.base_url}): {e}")
            logger.info("请确保 Ollama 正在运行: ollama serve")
            return False

    def validate_batch_statistics(self, dataset_dir):
        """
        验证批量统计数据的合理性
        
        Args:
            dataset_dir: 数据集目录
        """
        report_path = os.path.join(dataset_dir, "annotations", "dataset_report.json")
        
        if not os.path.exists(report_path):
            logger.warning("未找到数据集报告文件")
            return None

        with open(report_path, 'r', encoding='utf-8') as f:
            report = json.load(f)

        summary = report.get("summary", {})
        size_stats = report.get("size_statistics", {})
        cat_dist = report.get("category_distribution", {})

        # 构建分析提示词
        prompt = self.prompt_template.format(
            image_id="batch_analysis",
            num_rocks=summary.get("total_annotations", 0),
            distribution=json.dumps(cat_dist, ensure_ascii=False),
            avg_size=size_stats.get("avg_meters", 0),
            size_range=f"{size_stats.get('min_meters', 0):.4f} - {size_stats.get('max_meters', 0):.4f}",
            num_annotations=summary.get("total_annotations", 0),
            coverage_ratio=report.get("coverage_percent", 0),
        )

        response = self._call_ollama(prompt)
        
        if response:
            validation_record = {
                "type": "batch_statistics",
                "timestamp": datetime.now().isoformat(),
                "prompt": prompt[:200],
                "response": response,
            }
            self.validation_history.append(validation_record)
            
            # 保存验证结果
            self._save_validation_result(validation_record, dataset_dir)
            
            print("\n" + "=" * 60)
            print("[Qwen 数据质量评估结果]")
            print("=" * 60)
            print(response)
            print("=" * 60)

        return response

    def validate_single_image(self, image_path, annotation_data):
        """
        对单张图像进行详细质量评估（需要图像+标注）
        
        Args:
            image_path: 图像文件路径
            annotation_data: 该图像的标注数据字典
        """
        stats = annotation_data.get("statistics", {})
        annotations = annotation_data.get("annotations", [])
        
        # 统计各类别数量
        type_counts = {}
        for ann in annotations:
            attrs = ann.get("attributes", {})
            rock_type = attrs.get("rock_type", "unknown")
            type_counts[rock_type] = type_counts.get(rock_type, 0) + 1

        prompt = f"""请仔细分析这张石头颗粒物检测图像的质量：

图像信息：
- 石头数量：{stats.get('num_rocks', 0)}
- 标注框数量：{len(annotations)}
- 各类型分布：{json.dumps(type_counts, ensure_ascii=False)}
- 平均粒径：{stats.get('avg_size_meters', 0):.4f}米
- 图像覆盖率：{stats.get('coverage_percent', 0)}%

请从以下维度评估（每项1-10分）并说明理由：
1. 真实感：是否接近真实拍摄的照片效果？
2. 多样性：石头的形状、大小、颜色、排列是否有足够变化？
3. 标注准确性：边界框位置和大小是否准确包裹目标？
4. 遮挡处理：被遮挡的石头的标注是否合理？
5. 训练适用性：这张图是否适合用于训练目标检测模型？

总分：__/50
改进建议："""

        response = self._call_ollama(prompt, image_path)

        if response:
            validation_record = {
                "type": "single_image",
                "image_path": image_path,
                "timestamp": datetime.now().isoformat(),
                "response": response,
            }
            self.validation_history.append(validation_record)
            return response

        return None

    def generate_improvement_suggestions(self, dataset_dir):
        """
        基于整体数据分布，生成数据增强建议
        """
        report_path = os.path.join(dataset_dir, "annotations", "dataset_report.json")
        
        if not os.path.exists(report_path):
            return None

        with open(report_path, 'r', encoding='utf-8') as f:
            report = json.load(f)

        cat_dist = report.get("category_distribution", {})
        size_dist = report.get("size_category_distribution", {})

        prompt = f"""你是一个计算机视觉数据集专家。基于以下合成石头颗粒物数据集的统计数据，
给出具体的数据增强和改进建议。

当前数据分布：
类别分布 (COCO categories): {json.dumps(cat_dist, ensure_ascii=False)}
粒径分布 (size categories): {json.dumps(size_dist, ensure_ascii=False)}

请从以下几个方面给出建议：

1. **类别平衡**：当前各类别数量是否均衡？如果不均衡，如何调整？
2. **粒径多样性**：不同大小的石头比例是否合理？是否缺少某些尺寸范围？
3. **场景多样性**：建议增加哪些场景变化来提高模型泛化能力？
4. **困难样本**：建议增加哪些类型的困难样本来提升模型鲁棒性？
   - 例如：严重遮挡、密集排列、极端光照、小目标等
5. **数据增强策略**：除了生成更多数据，还可以使用哪些传统数据增强方法？
6. **配置调整建议**：对当前的生成参数有什么优化建议？

请以结构化的方式输出建议，包含具体的参数推荐值。"""

        response = self._call_ollama(prompt)

        if response:
            suggestions_path = os.path.join(dataset_dir, "annotations", 
                                             "qwen_improvement_suggestions.md")
            with open(suggestions_path, 'w', encoding='utf-8') as f:
                f.write(f"# Qwen 数据集改进建议\n\n")
                f.write(f"生成时间: {datetime.now().isoformat()}\n\n")
                f.write(response)
            
            logger.info(f"改进建议已保存: {suggestions_path}")
            print("\n[Qwen 改进建议]")
            print(response)

        return response

    def run_validation(self, dataset_dir):
        """
        执行完整的数据质量验证流程
        
        Args:
            dataset_dir: 数据集根目录
        """
        logger.info("=" * 60)
        logger.info("启动 Ollama/Qwen 数据质量验证")
        logger.info("=" * 60)

        # 检查服务可用性
        if not self._check_ollama_available():
            logger.error("Ollama 服务不可用，跳过验证")
            print("\n[提示] 请确保 Ollama 正在运行:")
            print("  1. 启动终端运行: ollama serve")
            print(f"  2. 拉取模型: ollama pull {self.model}")
            print("  3. 使用 --validate 参数重新运行验证")
            return False

        print("\n正在连接本地 Qwen 模型进行数据分析...")

        # 步骤1: 批量统计分析
        print("\n[1/3] 分析数据集整体统计...")
        self.validate_batch_statistics(dataset_dir)

        # 步骤2: 抽样图像质量检查
        print("\n[2/3] 抽样检查图像质量...")
        images_dir = os.path.join(dataset_dir, "images")
        if os.path.exists(images_dir):
            images = sorted([f for f in os.listdir(images_dir) if f.endswith('.png')])
            # 抽样3张图像进行检查
            sample_size = min(3, len(images))
            sample_indices = [int(len(images) * i / sample_size) for i in range(sample_size)]
            
            for idx in sample_indices:
                img_name = images[idx]
                img_path = os.path.join(images_dir, img_name)
                image_id = img_name.replace('.png', '')
                
                # 尝试加载该图像的统计信息
                ann_path = os.path.join(dataset_dir, "annotations", "dataset_report.json")
                annotation_data = {"statistics": {}}
                
                print(f"  检查图像: {img_name}")
                self.validate_single_image(img_path, annotation_data)

        # 步骤3: 生成改进建议
        print("\n[3/3] 生成数据增强建议...")
        self.generate_improvement_suggestions(dataset_dir)

        # 保存完整验证历史
        history_path = os.path.join(dataset_dir, "annotations", "validation_history.json")
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.validation_history, f, indent=2, ensure_ascii=False, default=str)

        logger.info("验证完成！")
        return True

    def _save_validation_result(self, record, dataset_dir):
        """保存单次验证结果"""
        val_dir = os.path.join(dataset_dir, "annotations", "validations")
        os.makedirs(val_dir, exist_ok=True)
        
        timestamp = record["timestamp"].replace(":", "-").replace(".", "-")
        filename = f"validation_{timestamp}.json"
        filepath = os.path.join(val_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(record, f, indent=2, ensure_ascii=False)


def check_and_pull_model(model_name="qwen2.5:7b"):
    """辅助函数：检查并拉取Ollama模型"""
    try:
        import subprocess
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=10
        )
        
        if model_name in result.stdout:
            print(f"[OK] 模型 {model_name} 已安装")
            return True
        else:
            print(f"[INFO] 正在拉取模型 {model_name}，这可能需要几分钟...")
            subprocess.run(["ollama", "pull", model_name], timeout=600)
            return True
    except FileNotFoundError:
        print("[ERROR] Ollama CLI 未找到。请先安装 Ollama: https://ollama.ai")
        return False
    except Exception as e:
        print(f"[ERROR] 操作失败: {e}")
        return False


if __name__ == "__main__":
    # 独立测试模式
    from config import OLLAMA_CONFIG, OUTPUT_DIR
    
    logging.basicConfig(level=logging.INFO)
    
    validator = OllamaValidator(OLLAMA_CONFIG)
    
    if os.path.exists(OUTPUT_DIR):
        validator.run_validation(OUTPUT_DIR)
    else:
        print(f"数据集目录不存在: {OUTPUT_DIR}")
        print("请先生成数据集: python generate.py")
