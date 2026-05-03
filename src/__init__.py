from .vision.yolo_classifier import WasteClassifier, DetectionResult
from .llm.interaction_manager import LLMInterface, InteractionResponse
from .carbon.points_manager import (
    CarbonPointsManager, 
    CarbonTransaction, 
    UserCarbonProfile
)
from .tracking.object_tracker import (
    ObjectTracker, 
    TrackedObject, 
    RecyclingZone
)
from .dashboard.digital_twin import (
    DigitalTwinDashboard, 
    CommunityStats, 
    RealTimeData
)

__version__ = "1.0.0"
__author__ = "GreenFootprint Team"
