import os
import sys
import cv2
import numpy as np
import random
import time
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.logger import get_logger, get_performance_monitor, PerformanceMonitor
from src.core.config import get_config, YoloConfig


logger = get_logger("WasteClassifier")
config = get_config()


@dataclass
class DetectionResult:
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]
    waste_type: str
    recycling_guide: str
    carbon_points: float
    timestamp: datetime = field(default_factory=datetime.now)
    model_source: str = "unknown"


WASTE_CATEGORIES = {
    "plastic": {
        "classes": ["bottle", "plastic", "bag", "container", "cup", "box", "packaging", "wrapper"],
        "guide": "请放入可回收塑料垃圾桶",
        "points_multiplier": 1.2,
        "carbon_reduction_kg": 0.05
    },
    "paper": {
        "classes": ["book", "paper", "cardboard", "box", "newspaper", "magazine", "envelope"],
        "guide": "请放入可回收纸张垃圾桶",
        "points_multiplier": 1.0,
        "carbon_reduction_kg": 0.03
    },
    "metal": {
        "classes": ["can", "metal", "battery", "tin", "aluminum", "steel", "scrap"],
        "guide": "请放入金属垃圾桶",
        "points_multiplier": 1.5,
        "carbon_reduction_kg": 0.08
    },
    "glass": {
        "classes": ["glass", "jar", "bottle", "wine", "beer", "vase", "window"],
        "guide": "请放入玻璃垃圾桶",
        "points_multiplier": 1.3,
        "carbon_reduction_kg": 0.04
    },
    "organic": {
        "classes": ["apple", "banana", "orange", "food", "organic", "vegetable", "fruit", "peel", "bone"],
        "guide": "请放入厨余垃圾桶",
        "points_multiplier": 0.8,
        "carbon_reduction_kg": 0.02
    },
    "electronic": {
        "classes": ["phone", "laptop", "charger", "battery", "electronics", "computer", "tv", "monitor", "cable"],
        "guide": "请放入电子废弃物回收点",
        "points_multiplier": 2.0,
        "carbon_reduction_kg": 0.15
    },
    "hazardous": {
        "classes": ["battery", "chemical", "paint", "medicine", "drug", "poison", "toxic", "corrosive"],
        "guide": "请放入有害垃圾回收点",
        "points_multiplier": 0.5,
        "carbon_reduction_kg": 0.01
    },
    "other": {
        "classes": [],
        "guide": "请放入其他垃圾桶",
        "points_multiplier": 0.3,
        "carbon_reduction_kg": 0.005
    }
}


class WasteClassifier:
    def __init__(
        self,
        model_path: Optional[str] = None,
        config_override: Optional[YoloConfig] = None,
        enable_performance_monitor: bool = True
    ):
        self.logger = get_logger("WasteClassifier")
        self.perf_monitor = get_performance_monitor(self.logger) if enable_performance_monitor else None
        
        self.yolo_config = config_override or config.yolo
        
        if model_path:
            self.model_path = model_path
        else:
            self.model_path = self.yolo_config.model_path
        
        self.confidence_threshold = self.yolo_config.confidence_threshold
        self.iou_threshold = self.yolo_config.iou_threshold
        self.base_carbon_points = config.carbon.base_points
        
        self.model: Optional[Any] = None
        self.class_names: Dict[int, str] = {}
        self._is_simulated = False
        
        self._detection_count = 0
        self._successful_detections = 0
        self._failed_detections = 0
        self._last_detection_time = 0.0
        
        self._init_model()
        
    def _init_model(self):
        self.logger.info(
            "Initializing WasteClassifier",
            model_path=self.model_path,
            confidence_threshold=self.confidence_threshold,
            iou_threshold=self.iou_threshold
        )
        
        try:
            self.model = self._load_yolo_model()
            if self.model:
                self.class_names = self.model.names if hasattr(self.model, 'names') else {}
                self._is_simulated = False
                self.logger.info(
                    "YOLO model loaded successfully",
                    num_classes=len(self.class_names),
                    class_names=list(self.class_names.values())[:10] if len(self.class_names) > 10 else list(self.class_names.values())
                )
            else:
                self._fallback_to_simulated()
                
        except Exception as e:
            self.logger.log_exception("Failed to initialize YOLO model", e)
            self._fallback_to_simulated()
    
    def _load_yolo_model(self) -> Optional[Any]:
        model_path = Path(self.model_path)
        
        if not model_path.exists():
            self.logger.warning(
                "Model file not found, attempting to download",
                model_path=str(model_path)
            )
            
            try:
                from ultralytics import YOLO
                
                model_name = model_path.name
                if model_name.endswith('.pt'):
                    model = YOLO(model_name)
                    self.logger.info(
                        "Model downloaded from Ultralytics",
                        model_name=model_name
                    )
                    return model
                else:
                    return None
                    
            except ImportError:
                self.logger.error("ultralytics package not installed")
                return None
            except Exception as e:
                self.logger.log_exception("Failed to download model", e)
                return None
        
        try:
            from ultralytics import YOLO
            
            model = YOLO(str(model_path))
            self.logger.info(
                "Model loaded from file",
                model_path=str(model_path)
            )
            return model
            
        except ImportError:
            self.logger.error("ultralytics package not installed, cannot load model")
            return None
        except Exception as e:
            self.logger.log_exception("Failed to load model from file", e)
            return None
    
    def _fallback_to_simulated(self):
        self._is_simulated = True
        self.model = None
        self.class_names = {}
        
        self.logger.warning(
            "Falling back to simulated detection mode",
            reason="Model initialization failed"
        )
        
        print("=" * 60)
        print("⚠️  警告：YOLO模型加载失败，系统将使用模拟检测模式")
        print("    这意味着系统将生成模拟数据用于演示")
        print("    要启用真实检测，请确保：")
        print("    1. 已安装 ultralytics 包: pip install ultralytics")
        print("    2. 模型文件路径正确")
        print("=" * 60)
    
    def is_simulated(self) -> bool:
        return self._is_simulated
    
    def get_status(self) -> Dict[str, Any]:
        return {
            "model_loaded": self.model is not None,
            "is_simulated": self._is_simulated,
            "model_path": self.model_path,
            "confidence_threshold": self.confidence_threshold,
            "detection_count": self._detection_count,
            "successful_detections": self._successful_detections,
            "failed_detections": self._failed_detections,
            "class_names_count": len(self.class_names)
        }
    
    def _classify_waste_type(self, class_name: str) -> Tuple[str, str, float, float]:
        class_name_lower = class_name.lower()
        
        for waste_type, info in WASTE_CATEGORIES.items():
            if waste_type == "other":
                continue
            
            for category_class in info["classes"]:
                if category_class in class_name_lower or class_name_lower in category_class:
                    base_points = self.base_carbon_points * info["points_multiplier"]
                    return (
                        waste_type,
                        info["guide"],
                        base_points,
                        info["carbon_reduction_kg"]
                    )
        
        other_info = WASTE_CATEGORIES["other"]
        return (
            "other",
            other_info["guide"],
            self.base_carbon_points * other_info["points_multiplier"],
            other_info["carbon_reduction_kg"]
        )
    
    def detect_from_image(self, image: np.ndarray) -> List[DetectionResult]:
        self._detection_count += 1
        
        if image is None:
            self.logger.error("Image is None")
            self._failed_detections += 1
            return []
        
        if len(image.shape) < 2:
            self.logger.error(
                "Invalid image shape",
                shape=image.shape
            )
            self._failed_detections += 1
            return []
        
        if self.perf_monitor:
            self.perf_monitor.start_timer("detection")
        
        start_time = time.time()
        
        try:
            if self._is_simulated or self.model is None:
                results = self._simulate_detection(image)
            else:
                results = self._real_detection(image)
            
            self._last_detection_time = time.time() - start_time
            self._successful_detections += 1
            
            if self.perf_monitor:
                self.perf_monitor.stop_timer(
                    "detection",
                    detections_count=len(results),
                    simulated=self._is_simulated
                )
            
            self.logger.debug(
                "Detection completed",
                count=len(results),
                duration_ms=self._last_detection_time * 1000,
                simulated=self._is_simulated
            )
            
            return results
            
        except Exception as e:
            self._failed_detections += 1
            self._last_detection_time = time.time() - start_time
            
            self.logger.log_exception(
                "Detection failed",
                e,
                image_shape=image.shape,
                duration_ms=self._last_detection_time * 1000
            )
            
            return []
    
    def _real_detection(self, image: np.ndarray) -> List[DetectionResult]:
        if self.model is None:
            return []
        
        try:
            results = self.model(
                image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                max_det=self.yolo_config.max_det,
                verbose=self.yolo_config.verbose,
                half=self.yolo_config.half_precision
            )
            
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                
                for box in boxes:
                    try:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        class_id = int(box.cls[0].item())
                        confidence = float(box.conf[0].item())
                        
                        class_name = self.class_names.get(class_id, "unknown")
                        
                        waste_type, recycling_guide, carbon_points, carbon_reduction = self._classify_waste_type(class_name)
                        
                        confidence_bonus = config.carbon.calculate_confidence_bonus(confidence)
                        total_points = carbon_points + confidence_bonus
                        
                        detection = DetectionResult(
                            class_name=class_name,
                            class_id=class_id,
                            confidence=confidence,
                            bbox=(x1, y1, x2, y2),
                            waste_type=waste_type,
                            recycling_guide=recycling_guide,
                            carbon_points=total_points,
                            model_source="yolo_real"
                        )
                        
                        detections.append(detection)
                        
                    except Exception as e:
                        self.logger.log_exception("Error processing detection box", e)
                        continue
            
            return detections
            
        except Exception as e:
            self.logger.log_exception("Real detection failed", e)
            raise
    
    def _simulate_detection(self, image: np.ndarray) -> List[DetectionResult]:
        h, w = image.shape[:2]
        
        num_objects = random.randint(1, 3)
        detections = []
        
        common_objects = [
            ("bottle", "plastic", "请放入可回收塑料垃圾桶", 1.2, 0.05),
            ("paper", "paper", "请放入可回收纸张垃圾桶", 1.0, 0.03),
            ("can", "metal", "请放入金属垃圾桶", 1.5, 0.08),
            ("glass_bottle", "glass", "请放入玻璃垃圾桶", 1.3, 0.04),
            ("banana", "organic", "请放入厨余垃圾桶", 0.8, 0.02),
            ("phone", "electronic", "请放入电子废弃物回收点", 2.0, 0.15),
            ("cardboard", "paper", "请放入可回收纸张垃圾桶", 1.0, 0.03),
            ("plastic_bag", "plastic", "请放入可回收塑料垃圾桶", 1.2, 0.05),
        ]
        
        for i in range(num_objects):
            selected = random.choice(common_objects)
            confidence = random.uniform(0.7, 0.95)
            
            obj_w = random.randint(60, 200)
            obj_h = random.randint(60, 200)
            
            x1 = random.randint(0, max(0, w - obj_w - 1))
            y1 = random.randint(0, max(0, h - obj_h - 1))
            x2 = min(w, x1 + obj_w)
            y2 = min(h, y1 + obj_h)
            
            base_points = self.base_carbon_points * selected[3]
            confidence_bonus = config.carbon.calculate_confidence_bonus(confidence)
            total_points = base_points + confidence_bonus
            
            detection = DetectionResult(
                class_name=selected[0],
                class_id=i,
                confidence=confidence,
                bbox=(x1, y1, x2, y2),
                waste_type=selected[1],
                recycling_guide=selected[2],
                carbon_points=total_points,
                model_source="simulated"
            )
            
            detections.append(detection)
        
        self.logger.debug(
            "Simulated detection generated",
            count=len(detections)
        )
        
        return detections
    
    def detect_from_file(self, file_path: str) -> List[DetectionResult]:
        self.logger.info(
            "Detecting from file",
            file_path=file_path
        )
        
        try:
            if not os.path.exists(file_path):
                self.logger.error(
                    "File not found",
                    file_path=file_path
                )
                return []
            
            image = cv2.imread(file_path)
            if image is None:
                self.logger.error(
                    "Failed to read image",
                    file_path=file_path
                )
                return []
            
            return self.detect_from_image(image)
            
        except Exception as e:
            self.logger.log_exception(
                "File detection failed",
                e,
                file_path=file_path
            )
            return []
    
    def visualize_detection(
        self,
        image: np.ndarray,
        detections: List[DetectionResult],
        show_confidence: bool = True,
        show_carbon_points: bool = True,
        show_recycling_guide: bool = True
    ) -> np.ndarray:
        if image is None:
            self.logger.warning("Cannot visualize: image is None")
            return np.zeros((480, 640, 3), dtype=np.uint8)
        
        output = image.copy()
        
        if len(detections) == 0:
            cv2.putText(
                output,
                "No objects detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )
            return output
        
        colors = {
            "plastic": (0, 128, 255),
            "paper": (255, 255, 0),
            "metal": (128, 128, 128),
            "glass": (0, 255, 255),
            "organic": (0, 255, 0),
            "electronic": (128, 0, 128),
            "hazardous": (255, 0, 0),
            "other": (0, 0, 0)
        }
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            color = colors.get(detection.waste_type, (0, 255, 0))
            
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            label_parts = []
            label_parts.append(detection.class_name)
            if show_confidence:
                label_parts.append(f"({detection.confidence:.2f})")
            
            label = " ".join(label_parts)
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            
            cv2.rectangle(
                output,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            cv2.putText(
                output,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                1
            )
            
            y_offset = y2 + 20
            
            waste_label = f"Type: {detection.waste_type}"
            cv2.putText(
                output,
                waste_label,
                (x1, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )
            y_offset += 18
            
            if show_carbon_points:
                points_label = f"Carbon: +{detection.carbon_points:.1f} pts"
                cv2.putText(
                    output,
                    points_label,
                    (x1, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1
                )
                y_offset += 18
            
            if show_recycling_guide:
                guide_text = detection.recycling_guide[:25] + "..." if len(detection.recycling_guide) > 25 else detection.recycling_guide
                cv2.putText(
                    output,
                    guide_text,
                    (x1, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1
                )
        
        h, w = output.shape[:2]
        
        if self._is_simulated:
            cv2.putText(
                output,
                "SIMULATED MODE",
                (w - 220, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )
        
        total_points = sum(d.carbon_points for d in detections)
        cv2.putText(
            output,
            f"Objects: {len(detections)} | Points: +{total_points:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        return output
    
    def get_statistics(self, detections: List[DetectionResult]) -> Dict[str, Any]:
        if len(detections) == 0:
            return {
                "count": 0,
                "total_carbon_points": 0.0,
                "total_carbon_reduction_kg": 0.0,
                "by_type": {},
                "is_simulated": self._is_simulated
            }
        
        total_carbon = sum(d.carbon_points for d in detections)
        
        by_type = {}
        for detection in detections:
            if detection.waste_type not in by_type:
                by_type[detection.waste_type] = {
                    "count": 0,
                    "total_carbon_points": 0.0,
                    "items": []
                }
            by_type[detection.waste_type]["count"] += 1
            by_type[detection.waste_type]["total_carbon_points"] += detection.carbon_points
            by_type[detection.waste_type]["items"].append({
                "class_name": detection.class_name,
                "confidence": detection.confidence,
                "carbon_points": detection.carbon_points
            })
        
        avg_confidence = sum(d.confidence for d in detections) / len(detections) if detections else 0.0
        
        return {
            "count": len(detections),
            "total_carbon_points": total_carbon,
            "average_confidence": avg_confidence,
            "by_type": by_type,
            "is_simulated": self._is_simulated,
            "detection_time_ms": self._last_detection_time * 1000
        }
    
    def batch_detect(
        self,
        images: List[np.ndarray],
        batch_size: int = 4
    ) -> List[List[DetectionResult]]:
        self.logger.info(
            "Starting batch detection",
            num_images=len(images),
            batch_size=batch_size
        )
        
        all_results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            self.logger.debug(
                "Processing batch",
                batch_index=i // batch_size,
                batch_size=len(batch)
            )
            
            for image in batch:
                results = self.detect_from_image(image)
                all_results.append(results)
        
        self.logger.info(
            "Batch detection completed",
            total_images=len(all_results),
            total_detections=sum(len(r) for r in all_results)
        )
        
        return all_results
    
    def export_detections(
        self,
        detections: List[DetectionResult],
        format: str = "json"
    ) -> str:
        export_data = {
            "export_time": datetime.now().isoformat(),
            "is_simulated": self._is_simulated,
            "detections": [
                {
                    "class_name": d.class_name,
                    "class_id": d.class_id,
                    "confidence": d.confidence,
                    "bbox": list(d.bbox),
                    "waste_type": d.waste_type,
                    "recycling_guide": d.recycling_guide,
                    "carbon_points": d.carbon_points,
                    "timestamp": d.timestamp.isoformat(),
                    "model_source": d.model_source
                }
                for d in detections
            ],
            "statistics": self.get_statistics(detections)
        }
        
        if format == "json":
            import json
            return json.dumps(export_data, ensure_ascii=False, indent=2, default=str)
        else:
            self.logger.warning(
                "Unsupported export format",
                format=format
            )
            return ""
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.info(
            "WasteClassifier context exited",
            status=self.get_status()
        )
        if exc_type:
            self.logger.log_exception("Exception during classifier operation", exc_val)
        return False
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        metrics = {
            "detection_count": self._detection_count,
            "successful_detections": self._successful_detections,
            "failed_detections": self._failed_detections,
            "success_rate": self._successful_detections / self._detection_count if self._detection_count > 0 else 0.0,
            "last_detection_time_ms": self._last_detection_time * 1000
        }
        
        if self.perf_monitor:
            metrics["performance_monitor"] = self.perf_monitor.get_metrics_summary()
        
        return metrics
