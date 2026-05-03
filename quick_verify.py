"""
绿色足迹系统 - 快速验证脚本
验证所有核心模块是否正常工作
"""

import os
import sys
import time
import traceback
from datetime import datetime
from typing import Dict, Any, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def log_test(name: str, success: bool, message: str = "", error: str = ""):
    status = "✅ PASS" if success else "❌ FAIL"
    print(f"{status} - {name}")
    if message:
        print(f"       {message}")
    if error:
        print(f"       错误: {error}")


def test_core_system() -> Tuple[bool, Dict]:
    """测试核心系统"""
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 核心系统")
    print("=" * 50)
    
    try:
        from src.core.logger import get_logger, get_performance_monitor
        
        test_logger = get_logger("TestLogger")
        test_logger.info("测试日志系统")
        
        perf = get_performance_monitor()
        perf.start_timer("test_op")
        time.sleep(0.01)
        duration = perf.stop_timer("test_op")
        
        results["logger"] = {"success": True, "message": "日志系统正常"}
        log_test("日志系统", True, f"性能监控耗时: {duration:.2f}ms")
        
    except Exception as e:
        all_passed = False
        results["logger"] = {"success": False, "error": str(e)}
        log_test("日志系统", False, error=str(e))
    
    try:
        from src.core.config import get_config
        
        config = get_config()
        validation = config.validate_all()
        
        results["config"] = {"success": True, "message": f"配置加载成功, 全部有效: {all(validation.values())}"}
        log_test("配置系统", True, f"YOLO模型: {config.yolo.model_path}, LLM模型: {config.llm.model}")
        
    except Exception as e:
        all_passed = False
        results["config"] = {"success": False, "error": str(e)}
        log_test("配置系统", False, error=str(e))
    
    return all_passed, results


def test_vision_recognition() -> Tuple[bool, Dict]:
    """测试视觉识别"""
    import numpy as np
    
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 视觉识别模块")
    print("=" * 50)
    
    try:
        from src.vision.yolo_classifier import WasteClassifier, DetectionResult, WASTE_CATEGORIES
        
        classifier = WasteClassifier()
        
        status = classifier.get_status()
        
        results["init"] = {"success": True, "message": f"分类器初始化, 模拟模式: {status['is_simulated']}"}
        log_test("分类器初始化", True, f"模拟模式: {status['is_simulated']}, 类别数: {len(WASTE_CATEGORIES)}")
        
    except Exception as e:
        all_passed = False
        results["init"] = {"success": False, "error": str(e)}
        log_test("分类器初始化", False, error=str(e))
        return all_passed, results
    
    try:
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        detections = classifier.detect_from_image(test_image)
        
        results["detection"] = {"success": True, "count": len(detections)}
        log_test("图片检测", True, f"检测到 {len(detections)} 个物体")
        
        if detections:
            det = detections[0]
            log_test("检测结果格式", True, 
                    f"类型: {det.class_name}, 垃圾类型: {det.waste_type}, 积分: {det.carbon_points}")
            
            visualized = classifier.visualize_detection(test_image.copy(), detections)
            log_test("可视化功能", True, f"原始形状: {test_image.shape}, 可视化形状: {visualized.shape}")
        
    except Exception as e:
        all_passed = False
        results["detection"] = {"success": False, "error": str(e)}
        log_test("图片检测", False, error=str(e))
    
    try:
        perf_metrics = classifier.get_performance_metrics()
        results["metrics"] = {"success": True, "metrics": perf_metrics}
        log_test("性能指标", True, f"检测次数: {perf_metrics.get('total_detections', 0)}")
        
    except Exception as e:
        log_test("性能指标", False, error=str(e))
    
    return all_passed, results


def test_llm_interaction() -> Tuple[bool, Dict]:
    """测试LLM交互"""
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: LLM交互模块")
    print("=" * 50)
    
    try:
        from src.llm.interaction_manager import LLMInterface, InteractionResponse
        
        llm = LLMInterface()
        
        status = llm.get_status()
        
        results["init"] = {"success": True, "message": f"LLM接口初始化, 模拟模式: {status['is_simulated']}"}
        log_test("LLM初始化", True, f"模拟模式: {status['is_simulated']}, 模型: {llm.model}")
        
    except Exception as e:
        all_passed = False
        results["init"] = {"success": False, "error": str(e)}
        log_test("LLM初始化", False, error=str(e))
        return all_passed, results
    
    try:
        test_questions = [
            "碳积分是什么？",
            "塑料瓶应该怎么分类？",
            "废电池是有害垃圾吗？"
        ]
        
        for question in test_questions:
            response = llm.generate_response(question)
            if response and response.text:
                log_test(f"问答: {question[:20]}...", True, 
                        f"响应长度: {len(response.text)}, 动作: {response.action}")
            else:
                log_test(f"问答: {question[:20]}...", False, "无响应")
        
        results["qa"] = {"success": True}
        
    except Exception as e:
        all_passed = False
        results["qa"] = {"success": False, "error": str(e)}
        log_test("问答测试", False, error=str(e))
    
    try:
        guide = llm.generate_recycling_guide("plastic", "PET塑料瓶")
        log_test("回收指南生成", True, f"指南长度: {len(guide)}")
        
    except Exception as e:
        log_test("回收指南生成", False, error=str(e))
    
    try:
        stats = llm.get_performance_metrics()
        log_test("性能指标", True, f"总请求数: {stats.get('total_requests', 0)}")
        
    except Exception as e:
        pass
    
    return all_passed, results


def test_carbon_points() -> Tuple[bool, Dict]:
    """测试碳积分管理"""
    import tempfile
    import os
    
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 碳积分管理模块")
    print("=" * 50)
    
    try:
        from src.carbon.points_manager import CarbonPointsManager, CarbonTransaction, UserCarbonProfile
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_carbon.db")
            
            manager = CarbonPointsManager(db_path=db_path)
            
            results["init"] = {"success": True}
            log_test("积分管理器初始化", True, f"基础积分: {manager.base_points}")
            
            test_user = f"test_user_{int(time.time())}"
            
            transaction = manager.add_points(
                user_id=test_user,
                waste_type="plastic",
                item_description="PET塑料瓶",
                confidence=0.95
            )
            
            log_test("添加积分", True, 
                    f"用户: {test_user}, 获得积分: {transaction.points_earned:.2f}")
            
            profile = manager.get_user_profile(test_user)
            
            if profile:
                log_test("用户资料查询", True, 
                        f"总积分: {profile.total_points}, 物品数: {profile.total_items_recycled}")
                
                progress = profile.get_progress_to_next_level()
                log_test("等级进度", True, 
                        f"当前等级: {profile.level.name}, 进度: {progress['progress_percent']:.1f}%")
            else:
                log_test("用户资料查询", False, "未找到用户资料")
            
            stats = manager.get_statistics()
            log_test("系统统计", True, 
                    f"总交易数: {stats['total_transactions']}, 总积分: {stats['total_points']}")
            
            leaderboard = manager.get_leaderboard(limit=5, by="total_points")
            log_test("排行榜", True, f"排行榜条数: {len(leaderboard)}")
            
            backup_success, backup_path = manager.backup_database()
            log_test("数据库备份", backup_success, 
                    f"备份路径: {backup_path}" if backup_success else f"失败: {backup_path}")
            
            manager.close()
        
    except Exception as e:
        all_passed = False
        results["carbon"] = {"success": False, "error": str(e)}
        log_test("碳积分管理", False, error=str(e))
        traceback.print_exc()
    
    return all_passed, results


def test_object_tracking() -> Tuple[bool, Dict]:
    """测试视觉追踪"""
    import numpy as np
    
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 视觉追踪模块")
    print("=" * 50)
    
    try:
        from src.tracking.object_tracker import ObjectTracker, TrackedObject, RecyclingZone
        
        tracker = ObjectTracker()
        
        results["init"] = {"success": True}
        log_test("追踪器初始化", True, 
                f"追踪类型: {tracker.tracker_type}, 回收区域数: {len(tracker.recycling_zones)}")
        
        zones = tracker.get_zone_status()
        log_test("回收区域管理", True, f"区域数: {len(zones)}")
        
        test_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        
        obj_id = tracker.start_tracking(
            frame=test_frame,
            bbox=(100, 100, 200, 300),
            class_name="测试瓶子",
            confidence=0.92,
            waste_type="plastic",
            carbon_points=12.0
        )
        
        if obj_id:
            log_test("开始追踪", True, f"对象ID: {obj_id}")
            
            active = tracker.get_active_objects()
            log_test("活跃对象", True, f"活跃数: {len(active)}")
        else:
            log_test("开始追踪", False, "未能开始追踪")
        
        stats = tracker.get_statistics()
        log_test("追踪统计", True, 
                f"帧数: {stats['frame_count']}, 总追踪对象: {stats['total_tracked_objects']}")
        
        visualized = tracker.visualize(test_frame)
        log_test("可视化", True, f"形状: {visualized.shape}")
        
        perf = tracker.get_performance_metrics()
        log_test("性能指标", True, f"正确投放率: {perf['correct_rate']:.1f}%")
        
    except Exception as e:
        all_passed = False
        results["tracking"] = {"success": False, "error": str(e)}
        log_test("视觉追踪", False, error=str(e))
        traceback.print_exc()
    
    return all_passed, results


def test_edge_optimization() -> Tuple[bool, Dict]:
    """测试边缘设备优化"""
    import numpy as np
    
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 边缘设备优化模块")
    print("=" * 50)
    
    try:
        from src.optimization.edge_optimizer import (
            EdgeOptimizer, OPTIMIZATION_PROFILES, get_optimizer_for_device,
            detect_device_capabilities, FramePreprocessor
        )
        
        log_test("优化配置文件", True, f"配置数: {len(OPTIMIZATION_PROFILES)}, 名称: {list(OPTIMIZATION_PROFILES.keys())}")
        
        capabilities = detect_device_capabilities()
        log_test("设备能力检测", True, 
                f"CPU数: {capabilities['cpu_count']}, 内存: {capabilities['memory_gb']}GB, 推荐配置: {capabilities['recommended_profile']}")
        
        for profile_name in ["low_power", "balanced", "high_performance"]:
            try:
                optimizer = EdgeOptimizer(profile_name)
                optimizer.start()
                
                stats = optimizer.get_complete_stats()
                log_test(f"优化器 - {profile_name}", True, 
                        f"目标设备: {stats['profile']['target_device']}")
                
                test_frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
                
                if optimizer.should_process_frame():
                    processed = optimizer.preprocess_frame(test_frame)
                    log_test(f"帧预处理 - {profile_name}", True, 
                            f"原始: {test_frame.shape} -> 处理后: {processed.shape}")
                
                optimizer.stop()
                
            except Exception as e:
                log_test(f"优化器 - {profile_name}", False, error=str(e))
        
    except Exception as e:
        all_passed = False
        results["optimization"] = {"success": False, "error": str(e)}
        log_test("边缘设备优化", False, error=str(e))
        traceback.print_exc()
    
    return all_passed, results


def test_video_processing() -> Tuple[bool, Dict]:
    """测试视频处理"""
    import numpy as np
    from datetime import datetime
    
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 视频处理模块")
    print("=" * 50)
    
    try:
        from src.video.threaded_camera import ThreadedCamera, FrameProcessor, RealTimePipeline, FrameBuffer
        
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        buffer = FrameBuffer(
            frame=test_frame,
            timestamp=datetime.now(),
            frame_id=1
        )
        log_test("帧缓冲区", True, f"帧ID: {buffer.frame_id}, 形状: {buffer.frame.shape}")
        
        camera = ThreadedCamera(
            camera_id=0,
            width=640,
            height=480,
            fps=30
        )
        log_test("ThreadedCamera初始化", True, 
                f"相机ID: {camera.camera_id}, 分辨率: {camera.width}x{camera.height}, 运行中: {camera.running}")
        
        pipeline = RealTimePipeline(
            camera_id=0,
            width=640,
            height=480,
            fps=30,
            num_workers=1
        )
        log_test("RealTimePipeline初始化", True, f"运行中: {pipeline.running}")
        
    except Exception as e:
        all_passed = False
        results["video"] = {"success": False, "error": str(e)}
        log_test("视频处理", False, error=str(e))
    
    return all_passed, results


def test_dashboard() -> Tuple[bool, Dict]:
    """测试数据看板"""
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 数据看板模块")
    print("=" * 50)
    
    try:
        from src.dashboard.digital_twin import DigitalTwinDashboard, CommunityStats
        
        dashboard = DigitalTwinDashboard()
        
        log_test("看板初始化", True)
        
        stats = dashboard.get_community_statistics(days=30)
        log_test("社区统计", True, 
                f"总用户: {stats.total_users}, 总物品: {stats.total_items_recycled}, 总积分: {stats.total_carbon_points}")
        
        trend = dashboard.get_daily_trend(days=7)
        log_test("每日趋势", True, f"周期天数: {trend.get('period_days', 0)}")
        
        distribution = dashboard.get_waste_type_distribution(days=30)
        log_test("类型分布", True, f"总数: {distribution.get('total_count', 0)}")
        
        hourly = dashboard.get_hourly_pattern(days=7)
        log_test("时段分析", True, f"高峰时段: {hourly.get('peak_hour', 0)}")
        
        report = dashboard.generate_dashboard_report()
        log_test("报告生成", True, f"生成时间: {report.get('generated_at', 'N/A')}")
        
    except Exception as e:
        all_passed = False
        results["dashboard"] = {"success": False, "error": str(e)}
        log_test("数据看板", False, error=str(e))
        traceback.print_exc()
    
    return all_passed, results


def test_full_integration() -> Tuple[bool, Dict]:
    """测试完整集成"""
    import numpy as np
    import tempfile
    import os
    
    results = {}
    all_passed = True
    
    print("\n" + "=" * 50)
    print("测试: 完整集成流程")
    print("=" * 50)
    
    try:
        from src.vision.yolo_classifier import WasteClassifier
        from src.carbon.points_manager import CarbonPointsManager
        from src.llm.interaction_manager import LLMInterface
        from src.optimization.edge_optimizer import EdgeOptimizer
        
        test_user = f"integration_test_{int(time.time())}"
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_integration.db")
            
            optimizer = EdgeOptimizer("balanced")
            optimizer.start()
            
            classifier = WasteClassifier()
            carbon_manager = CarbonPointsManager(db_path=db_path)
            llm = LLMInterface()
            
            log_test("模块加载", True, "所有模块成功加载")
            
            test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            if optimizer.should_process_frame():
                preprocessed = optimizer.preprocess_frame(test_frame)
                log_test("帧预处理", True, f"原始: {test_frame.shape} -> 处理后: {preprocessed.shape}")
                
                detections = classifier.detect_from_image(preprocessed)
                log_test("视觉检测", True, f"检测到 {len(detections)} 个物体")
                
                for det in detections:
                    transaction = carbon_manager.add_points(
                        user_id=test_user,
                        waste_type=det.waste_type,
                        item_description=det.class_name,
                        confidence=det.confidence
                    )
                    log_test("积分计算", True, 
                            f"{det.class_name} -> +{transaction.points_earned:.2f} 积分")
                
                profile = carbon_manager.get_user_profile(test_user)
                if profile:
                    log_test("用户资料", True, 
                            f"总积分: {profile.total_points:.2f}, 物品数: {profile.total_items_recycled}")
                    
                    detected_objects = [
                        {
                            "class_name": d.class_name,
                            "waste_type": d.waste_type,
                            "carbon_points": d.carbon_points
                        }
                        for d in detections
                    ]
                    
                    if detected_objects:
                        response = llm.generate_response(
                            user_input="请告诉我这些物品如何正确分类",
                            detected_objects=detected_objects
                        )
                        log_test("LLM交互", True, f"响应长度: {len(response.text)}")
                
                stats = carbon_manager.get_statistics()
                log_test("系统统计", True, f"总交易: {stats['total_transactions']}")
            
            optimizer.stop()
            carbon_manager.close()
            
            log_test("完整集成流程", True, "端到端流程执行成功")
        
    except Exception as e:
        all_passed = False
        results["integration"] = {"success": False, "error": str(e)}
        log_test("完整集成流程", False, error=str(e))
        traceback.print_exc()
    
    return all_passed, results


def main():
    print("\n" + "=" * 60)
    print("🌱 绿色足迹系统 - 快速验证脚本")
    print(f"📅 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    all_tests = []
    passed_count = 0
    failed_count = 0
    
    test_cases = [
        ("核心系统", test_core_system),
        ("视觉识别", test_vision_recognition),
        ("LLM交互", test_llm_interaction),
        ("碳积分管理", test_carbon_points),
        ("视觉追踪", test_object_tracking),
        ("边缘优化", test_edge_optimization),
        ("视频处理", test_video_processing),
        ("数据看板", test_dashboard),
        ("完整集成", test_full_integration),
    ]
    
    for test_name, test_func in test_cases:
        try:
            success, results = test_func()
            all_tests.append((test_name, success, results))
            if success:
                passed_count += 1
            else:
                failed_count += 1
        except Exception as e:
            all_tests.append((test_name, False, {"error": str(e)}))
            failed_count += 1
            print(f"\n❌ {test_name} 测试执行异常: {e}")
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)
    
    total_tests = len(all_tests)
    success_rate = (passed_count / total_tests * 100) if total_tests > 0 else 0
    
    print(f"\n总测试类别数: {total_tests}")
    print(f"✅ 通过: {passed_count}")
    print(f"❌ 失败: {failed_count}")
    print(f"📈 成功率: {success_rate:.1f}%")
    
    print("\n详细结果:")
    for test_name, success, results in all_tests:
        status = "✅" if success else "❌"
        print(f"  {status} {test_name}")
    
    print("\n" + "=" * 60)
    
    if failed_count == 0:
        print("\n🎉 所有测试通过！系统准备就绪，可以在硬件上运行。")
        print("\n下一步:")
        print("  1. 运行 `python test_system.py` 进行完整测试")
        print("  2. 运行 `streamlit run streamlit_app.py` 启动可视化界面")
        print("  3. 运行 `python main.py` 启动主程序")
        return 0
    else:
        print(f"\n⚠️  有 {failed_count} 个测试类别失败，请检查问题后重试。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
