"""
简单的导入测试脚本
测试所有核心模块是否可以正常导入
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

results = {}

print("=" * 60)
print("模块导入测试")
print("=" * 60)

def test_import(name, module_path):
    try:
        __import__(module_path)
        print(f"✅ {name} - 导入成功")
        return True
    except Exception as e:
        print(f"❌ {name} - 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return False

print("\n1. 核心模块测试:")
test_import("logger", "src.core.logger")
test_import("config", "src.core.config")

print("\n2. 业务模块测试:")
test_import("vision (YOLO)", "src.vision.yolo_classifier")
test_import("llm", "src.llm.interaction_manager")
test_import("carbon", "src.carbon.points_manager")
test_import("tracking", "src.tracking.object_tracker")
test_import("dashboard", "src.dashboard.digital_twin")
test_import("optimization", "src.optimization.edge_optimizer")
test_import("video", "src.video.threaded_camera")

print("\n3. 主程序模块测试:")
test_import("main.py", "main")
test_import("streamlit_app.py", "streamlit_app")

print("\n" + "=" * 60)
print("导入测试完成")
print("=" * 60)
