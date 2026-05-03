import os
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


@dataclass
class YoloConfig:
    model_path: str = "models/yolov11n.pt"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: str = "auto"
    half_precision: bool = False
    max_det: int = 50
    agnostic_nms: bool = False
    augment: bool = False
    classes: Optional[list] = None
    verbose: bool = False
    
    def validate(self) -> bool:
        if not os.path.exists(self.model_path):
            return False
        if not (0 < self.confidence_threshold <= 1):
            return False
        if not (0 < self.iou_threshold <= 1):
            return False
        if self.imgsz < 32 or self.imgsz > 2048:
            return False
        return True


@dataclass
class LLMConfig:
    api_key: str = ""
    model: str = "gpt-4-turbo-preview"
    temperature: float = 0.7
    max_tokens: int = 1000
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    request_timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    enable_conversation_history: bool = True
    max_history_length: int = 10
    
    def validate(self) -> bool:
        if not self.api_key:
            return False
        if not (0 <= self.temperature <= 2):
            return False
        if not (0 < self.max_tokens <= 4096):
            return False
        return True


@dataclass
class CarbonPointsConfig:
    base_points: float = 10.0
    plastic_multiplier: float = 1.2
    metal_multiplier: float = 1.5
    glass_multiplier: float = 1.3
    paper_multiplier: float = 1.0
    organic_multiplier: float = 0.8
    electronic_multiplier: float = 2.0
    hazardous_multiplier: float = 0.5
    other_multiplier: float = 0.3
    
    confidence_bonus_high: float = 2.0
    confidence_bonus_medium: float = 1.0
    confidence_threshold_high: float = 0.9
    confidence_threshold_medium: float = 0.8
    
    level_thresholds: Dict[int, float] = field(default_factory=lambda: {
        1: 0,
        2: 100,
        3: 500,
        4: 2000,
        5: 5000
    })
    
    level_names: Dict[int, str] = field(default_factory=lambda: {
        1: "环保新手",
        2: "绿色参与者",
        3: "环保达人",
        4: "地球卫士",
        5: "传奇守护者"
    })
    
    achievements: Dict[str, Dict] = field(default_factory=lambda: {
        "first_recycle": {"name": "第一次回收", "condition": "first"},
        "ten_items": {"name": "10件回收者", "condition": "items", "value": 10},
        "hundred_items": {"name": "环保达人", "condition": "items", "value": 100},
        "seven_day_streak": {"name": "连续7天", "condition": "streak", "value": 7},
        "thirty_day_streak": {"name": "月度环保者", "condition": "streak", "value": 30},
        "five_hundred_points": {"name": "500积分成就", "condition": "points", "value": 500}
    })
    
    def get_multiplier(self, waste_type: str) -> float:
        multipliers = {
            "plastic": self.plastic_multiplier,
            "metal": self.metal_multiplier,
            "glass": self.glass_multiplier,
            "paper": self.paper_multiplier,
            "organic": self.organic_multiplier,
            "electronic": self.electronic_multiplier,
            "hazardous": self.hazardous_multiplier,
            "other": self.other_multiplier
        }
        return multipliers.get(waste_type, self.other_multiplier)
    
    def calculate_confidence_bonus(self, confidence: float) -> float:
        if confidence >= self.confidence_threshold_high:
            return self.confidence_bonus_high
        elif confidence >= self.confidence_threshold_medium:
            return self.confidence_bonus_medium
        return 0.0


@dataclass
class TrackingConfig:
    tracker_type: str = "csrt"
    max_frames_lost: int = 30
    min_confidence_for_tracking: float = 0.6
    trajectory_buffer_size: int = 50
    iou_threshold_for_match: float = 0.3
    enable_zone_detection: bool = True
    enable_disposal_detection: bool = True
    
    supported_trackers: list = field(default_factory=lambda: ["csrt", "kcf", "mosse", "medianflow", "goturn"])
    
    def validate(self) -> bool:
        if self.tracker_type not in self.supported_trackers:
            return False
        if not (0 < self.iou_threshold_for_match <= 1):
            return False
        return True


@dataclass
class DatabaseConfig:
    url: str = "sqlite:///./green_footprint.db"
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10
    pool_timeout: float = 30.0
    pool_recycle: float = 3600.0
    enable_backup: bool = True
    backup_interval_hours: int = 24
    max_backup_files: int = 7
    
    @property
    def sqlite_path(self) -> str:
        if self.url.startswith("sqlite:///"):
            return self.url.replace("sqlite:///", "")
        return "./green_footprint.db"


@dataclass
class VideoConfig:
    camera_id: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    buffer_size: int = 1
    enable_threading: bool = True
    max_queue_size: int = 30
    processing_interval_ms: int = 50
    show_display: bool = True
    record_output: bool = False
    output_path: str = "output.avi"
    codec: str = "MJPG"
    
    def validate(self) -> bool:
        if self.width < 32 or self.height < 32:
            return False
        if self.fps < 1 or self.fps > 120:
            return False
        return True


@dataclass
class SystemConfig:
    yolo: YoloConfig = field(default_factory=YoloConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    carbon: CarbonPointsConfig = field(default_factory=CarbonPointsConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    
    log_level: str = "INFO"
    log_dir: str = "logs"
    debug_mode: bool = False
    
    def __post_init__(self):
        self._load_from_env()
    
    def _load_from_env(self):
        if os.getenv("YOLO_MODEL_PATH"):
            self.yolo.model_path = os.getenv("YOLO_MODEL_PATH")
        
        if os.getenv("YOLO_CONFIDENCE_THRESHOLD"):
            self.yolo.confidence_threshold = float(os.getenv("YOLO_CONFIDENCE_THRESHOLD"))
        
        if os.getenv("YOLO_IOU_THRESHOLD"):
            self.yolo.iou_threshold = float(os.getenv("YOLO_IOU_THRESHOLD"))
        
        if os.getenv("OPENAI_API_KEY"):
            self.llm.api_key = os.getenv("OPENAI_API_KEY")
        
        if os.getenv("OPENAI_MODEL"):
            self.llm.model = os.getenv("OPENAI_MODEL")
        
        if os.getenv("LLM_TEMPERATURE"):
            self.llm.temperature = float(os.getenv("LLM_TEMPERATURE"))
        
        if os.getenv("BASE_CARBON_POINTS"):
            self.carbon.base_points = float(os.getenv("BASE_CARBON_POINTS"))
        
        if os.getenv("PLASTIC_MULTIPLIER"):
            self.carbon.plastic_multiplier = float(os.getenv("PLASTIC_MULTIPLIER"))
        
        if os.getenv("METAL_MULTIPLIER"):
            self.carbon.metal_multiplier = float(os.getenv("METAL_MULTIPLIER"))
        
        if os.getenv("GLASS_MULTIPLIER"):
            self.carbon.glass_multiplier = float(os.getenv("GLASS_MULTIPLIER"))
        
        if os.getenv("PAPER_MULTIPLIER"):
            self.carbon.paper_multiplier = float(os.getenv("PAPER_MULTIPLIER"))
        
        if os.getenv("ORGANIC_MULTIPLIER"):
            self.carbon.organic_multiplier = float(os.getenv("ORGANIC_MULTIPLIER"))
        
        if os.getenv("ELECTRONIC_MULTIPLIER"):
            self.carbon.electronic_multiplier = float(os.getenv("ELECTRONIC_MULTIPLIER"))
        
        if os.getenv("TRACKER_TYPE"):
            self.tracking.tracker_type = os.getenv("TRACKER_TYPE")
        
        if os.getenv("DATABASE_URL"):
            self.database.url = os.getenv("DATABASE_URL")
        
        if os.getenv("API_HOST"):
            self.api_host = os.getenv("API_HOST")
        
        if os.getenv("API_PORT"):
            self.api_port = int(os.getenv("API_PORT"))
        
        if os.getenv("STREAMLIT_PORT"):
            self.streamlit_port = int(os.getenv("STREAMLIT_PORT"))
        
        if os.getenv("DEBUG_MODE"):
            self.debug_mode = os.getenv("DEBUG_MODE").lower() == "true"
        
        if os.getenv("LOG_LEVEL"):
            self.log_level = os.getenv("LOG_LEVEL")
    
    def save_to_file(self, filepath: str):
        config_dict = {
            "yolo": self.yolo.__dict__,
            "llm": {k: v for k, v in self.llm.__dict__.items() if k != "api_key"},
            "carbon": self.carbon.__dict__,
            "tracking": self.tracking.__dict__,
            "database": {k: v for k, v in self.database.__dict__.items() if k != "url"},
            "video": self.video.__dict__,
            "log_level": self.log_level,
            "log_dir": self.log_dir,
            "debug_mode": self.debug_mode
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False, default=str)
    
    @classmethod
    def load_from_file(cls, filepath: str) -> 'SystemConfig':
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        config = cls()
        
        if "yolo" in config_dict:
            for key, value in config_dict["yolo"].items():
                if hasattr(config.yolo, key):
                    setattr(config.yolo, key, value)
        
        if "llm" in config_dict:
            for key, value in config_dict["llm"].items():
                if hasattr(config.llm, key) and key != "api_key":
                    setattr(config.llm, key, value)
        
        if "carbon" in config_dict:
            for key, value in config_dict["carbon"].items():
                if hasattr(config.carbon, key):
                    setattr(config.carbon, key, value)
        
        if "tracking" in config_dict:
            for key, value in config_dict["tracking"].items():
                if hasattr(config.tracking, key):
                    setattr(config.tracking, key, value)
        
        if "video" in config_dict:
            for key, value in config_dict["video"].items():
                if hasattr(config.video, key):
                    setattr(config.video, key, value)
        
        if "log_level" in config_dict:
            config.log_level = config_dict["log_level"]
        
        if "log_dir" in config_dict:
            config.log_dir = config_dict["log_dir"]
        
        if "debug_mode" in config_dict:
            config.debug_mode = config_dict["debug_mode"]
        
        return config
    
    def validate_all(self) -> Dict[str, bool]:
        return {
            "yolo": self.yolo.validate(),
            "llm": self.llm.validate() if self.llm.api_key else True,
            "tracking": self.tracking.validate(),
            "video": self.video.validate()
        }


_config_instance: Optional[SystemConfig] = None


def get_config() -> SystemConfig:
    global _config_instance
    if _config_instance is None:
        _config_instance = SystemConfig()
    return _config_instance


def set_config(config: SystemConfig):
    global _config_instance
    _config_instance = config
