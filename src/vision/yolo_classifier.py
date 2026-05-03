import os
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from ultralytics import YOLO
from dotenv import load_dotenv


@dataclass
class DetectionResult:
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]
    waste_type: str
    recycling_guide: str
    carbon_points: float


WASTE_CATEGORIES = {
    "plastic": {
        "classes": ["bottle", "plastic", "bag", "container"],
        "guide": "请放入可回收塑料垃圾桶",
        "points_multiplier": 1.2
    },
    "paper": {
        "classes": ["book", "paper", "cardboard", "box"],
        "guide": "请放入可回收纸张垃圾桶",
        "points_multiplier": 1.0
    },
    "metal": {
        "classes": ["can", "metal", "battery"],
        "guide": "请放入金属垃圾桶",
        "points_multiplier": 1.5
    },
    "glass": {
        "classes": ["glass", "jar", "bottle_glass"],
        "guide": "请放入玻璃垃圾桶",
        "points_multiplier": 1.3
    },
    "organic": {
        "classes": ["apple", "banana", "orange", "food", "organic"],
        "guide": "请放入厨余垃圾桶",
        "points_multiplier": 0.8
    },
    "electronic": {
        "classes": ["phone", "laptop", "charger", "battery", "electronics"],
        "guide": "请放入电子废弃物回收点",
        "points_multiplier": 2.0
    },
    "hazardous": {
        "classes": ["battery", "chemical", "paint"],
        "guide": "请放入有害垃圾回收点",
        "points_multiplier": 0.5
    },
    "other": {
        "classes": [],
        "guide": "请放入其他垃圾桶",
        "points_multiplier": 0.3
    }
}


class WasteClassifier:
    def __init__(self, model_path: Optional[str] = None):
        load_dotenv()
        
        self.model_path = model_path or os.getenv(
            "YOLO_MODEL_PATH", 
            "yolov11n.pt"
        )
        self.confidence_threshold = float(os.getenv(
            "YOLO_CONFIDENCE_THRESHOLD", 
            0.5
        ))
        self.iou_threshold = float(os.getenv(
            "YOLO_IOU_THRESHOLD", 
            0.45
        ))
        self.base_carbon_points = float(os.getenv(
            "BASE_CARBON_POINTS", 
            10
        ))
        
        self.model = self._load_model()
        self.class_names = self.model.names if self.model else {}
        
    def _load_model(self) -> Optional[YOLO]:
        try:
            model = YOLO(self.model_path)
            print(f"成功加载YOLO模型: {self.model_path}")
            return model
        except Exception as e:
            print(f"警告: 加载YOLO模型失败: {e}")
            print("将使用模拟分类器进行演示")
            return None
    
    def _classify_waste_type(self, class_name: str) -> Tuple[str, str, float]:
        class_name_lower = class_name.lower()
        
        for waste_type, info in WASTE_CATEGORIES.items():
            if waste_type == "other":
                continue
            
            for category_class in info["classes"]:
                if category_class in class_name_lower or class_name_lower in category_class:
                    return (
                        waste_type,
                        info["guide"],
                        info["points_multiplier"] * self.base_carbon_points
                    )
        
        return (
            "other",
            WASTE_CATEGORIES["other"]["guide"],
            WASTE_CATEGORIES["other"]["points_multiplier"] * self.base_carbon_points
        )
    
    def detect_from_image(self, image: np.ndarray) -> List[DetectionResult]:
        if self.model is None:
            return self._simulate_detection(image)
        
        try:
            results = self.model(
                image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold
            )
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        class_id = int(box.cls[0].item())
                        confidence = float(box.conf[0].item())
                        class_name = self.class_names[class_id] if class_id in self.class_names else "unknown"
                        
                        waste_type, recycling_guide, carbon_points = self._classify_waste_type(class_name)
                        
                        detection = DetectionResult(
                            class_name=class_name,
                            class_id=class_id,
                            confidence=confidence,
                            bbox=(x1, y1, x2, y2),
                            waste_type=waste_type,
                            recycling_guide=recycling_guide,
                            carbon_points=carbon_points
                        )
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"检测错误: {e}")
            return []
    
    def detect_from_file(self, file_path: str) -> List[DetectionResult]:
        try:
            image = cv2.imread(file_path)
            if image is None:
                raise ValueError(f"无法读取图像文件: {file_path}")
            return self.detect_from_image(image)
        except Exception as e:
            print(f"文件读取错误: {e}")
            return []
    
    def _simulate_detection(self, image: np.ndarray) -> List[DetectionResult]:
        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        common_objects = [
            ("bottle", "plastic", "请放入可回收塑料垃圾桶", 1.2),
            ("paper", "paper", "请放入可回收纸张垃圾桶", 1.0),
            ("can", "metal", "请放入金属垃圾桶", 1.5),
            ("glass_bottle", "glass", "请放入玻璃垃圾桶", 1.3),
            ("banana", "organic", "请放入厨余垃圾桶", 0.8),
            ("phone", "electronic", "请放入电子废弃物回收点", 2.0),
        ]
        
        import random
        selected = random.choice(common_objects)
        
        return [
            DetectionResult(
                class_name=selected[0],
                class_id=0,
                confidence=0.85,
                bbox=(center_x - 50, center_y - 50, center_x + 50, center_y + 50),
                waste_type=selected[1],
                recycling_guide=selected[2],
                carbon_points=selected[3] * self.base_carbon_points
            )
        ]
    
    def visualize_detection(self, image: np.ndarray, detections: List[DetectionResult]) -> np.ndarray:
        if len(detections) == 0:
            return image
        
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
            
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            label = f"{detection.class_name} ({detection.confidence:.2f})"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            
            cv2.rectangle(
                image,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            cv2.putText(
                image,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                1
            )
            
            waste_label = f"{detection.waste_type}: {detection.recycling_guide[:20]}..."
            cv2.putText(
                image,
                waste_label,
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )
            
            points_label = f"碳积分: +{detection.carbon_points:.1f}"
            cv2.putText(
                image,
                points_label,
                (x1, y2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )
        
        return image
    
    def get_statistics(self, detections: List[DetectionResult]) -> Dict:
        if len(detections) == 0:
            return {"count": 0, "total_carbon_points": 0, "by_type": {}}
        
        total_carbon = sum(d.carbon_points for d in detections)
        
        by_type = {}
        for detection in detections:
            if detection.waste_type not in by_type:
                by_type[detection.waste_type] = {
                    "count": 0,
                    "total_carbon_points": 0,
                    "items": []
                }
            by_type[detection.waste_type]["count"] += 1
            by_type[detection.waste_type]["total_carbon_points"] += detection.carbon_points
            by_type[detection.waste_type]["items"].append(detection.class_name)
        
        return {
            "count": len(detections),
            "total_carbon_points": total_carbon,
            "by_type": by_type
        }
