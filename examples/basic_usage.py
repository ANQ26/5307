#!/usr/bin/env python3
"""
绿色足迹系统 - 基础使用示例
=================================
这个示例展示了如何使用绿色足迹系统的核心功能：
1. 图像识别与垃圾分类
2. 碳积分管理
3. LLM交互
4. 数据看板
"""

import os
import sys
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vision.yolo_classifier import WasteClassifier
from src.llm.interaction_manager import LLMInterface
from src.carbon.points_manager import CarbonPointsManager
from src.tracking.object_tracker import ObjectTracker
from src.dashboard.digital_twin import DigitalTwinDashboard


def example_image_classification():
    """示例1: 图像识别与垃圾分类"""
    print("\n" + "=" * 60)
    print("示例1: 图像识别与垃圾分类")
    print("=" * 60)
    
    classifier = WasteClassifier()
    
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    print("正在进行图像检测...")
    detections = classifier.detect_from_image(test_image)
    
    print(f"\n检测结果:")
    print(f"  检测到 {len(detections)} 个物体")
    
    for i, det in enumerate(detections):
        print(f"\n  物体 {i+1}:")
        print(f"    类别: {det.class_name}")
        print(f"    垃圾类型: {det.waste_type}")
        print(f"    置信度: {det.confidence:.2f}")
        print(f"    回收指导: {det.recycling_guide}")
        print(f"    碳积分: +{det.carbon_points:.1f}")
    
    stats = classifier.get_statistics(detections)
    print(f"\n统计信息:")
    print(f"  总物品数: {stats['count']}")
    print(f"  总碳积分: +{stats['total_carbon_points']:.1f}")
    
    return detections


def example_carbon_points():
    """示例2: 碳积分管理"""
    print("\n" + "=" * 60)
    print("示例2: 碳积分管理")
    print("=" * 60)
    
    manager = CarbonPointsManager()
    
    user_id = "demo_user_123"
    
    print(f"\n处理用户: {user_id}")
    
    print("\n添加碳积分交易...")
    transactions = []
    
    waste_types = [
        ("plastic", "塑料瓶", 0.92),
        ("paper", "旧报纸", 0.85),
        ("metal", "铝罐", 0.95),
        ("glass", "玻璃瓶", 0.88),
        ("organic", "香蕉皮", 0.75),
        ("electronic", "旧手机", 0.90),
    ]
    
    for waste_type, item, confidence in waste_types:
        trans = manager.add_points(
            user_id=user_id,
            waste_type=waste_type,
            item_description=item,
            confidence=confidence,
            location="智能回收站A1"
        )
        transactions.append(trans)
        print(f"  +{trans.points:5.1f} 分 - {item} ({waste_type})")
    
    profile = manager.get_user_profile(user_id)
    
    if profile:
        print(f"\n用户资料:")
        print(f"  用户ID: {profile.user_id}")
        print(f"  等级: {profile.get_level_name()} (Lv.{profile.level})")
        print(f"  总积分: {profile.total_points:.1f}")
        print(f"  总回收: {profile.total_items_recycled} 件")
        print(f"  连续天数: {profile.streak_days} 天")
        
        if profile.achievements:
            print(f"  成就: {', '.join(profile.achievements)}")
    
    print(f"\n交易历史 (最近5条):")
    history = manager.get_transaction_history(user_id, limit=5)
    for trans in history:
        points_str = f"+{trans.points:.1f}" if trans.points > 0 else f"{trans.points:.1f}"
        print(f"  [{trans.timestamp.strftime('%H:%M:%S')}] {points_str:>8} 分 - {trans.item_description}")
    
    print(f"\n30天统计:")
    stats = manager.get_statistics(user_id=user_id, days=30)
    print(f"  交易次数: {stats['total_transactions']}")
    print(f"  总积分: {stats['total_points']:.1f}")
    print(f"  活跃天数: {stats['active_days']}")
    
    return manager


def example_llm_interaction():
    """示例3: LLM多模态交互"""
    print("\n" + "=" * 60)
    print("示例3: LLM多模态交互")
    print("=" * 60)
    
    llm = LLMInterface()
    
    test_objects = [
        {
            "class_name": "塑料瓶",
            "waste_type": "plastic",
            "confidence": 0.92,
            "carbon_points": 12.0,
            "recycling_guide": "请放入可回收塑料垃圾桶"
        },
        {
            "class_name": "铝罐",
            "waste_type": "metal",
            "confidence": 0.88,
            "carbon_points": 15.0,
            "recycling_guide": "请放入金属垃圾桶"
        }
    ]
    
    print("\n场景1: 检测到物品后的智能回复")
    response = llm.generate_response(
        user_input="请分析这些物品并提供指导",
        detected_objects=test_objects
    )
    
    print(f"\nAI回复:")
    print(f"  文本: {response.text[:200]}...")
    print(f"  动作: {response.action}")
    print(f"  置信度: {response.confidence:.2f}")
    print(f"  情感: {response.emotional_response}")
    
    print("\n场景2: 询问碳积分系统")
    response2 = llm.generate_response(
        user_input="碳积分是什么？怎么获取和使用？",
        context={"user_level": 2, "current_points": 150.0}
    )
    print(f"\nAI回复: {response2.text[:300]}...")
    
    print("\n场景3: 详细回收指南")
    guide = llm.generate_recycling_guide(
        waste_type="plastic",
        item_description="PET塑料瓶"
    )
    print(f"\n回收指南:")
    print(guide)
    
    return llm


def example_dashboard():
    """示例4: 数字化孪生看板"""
    print("\n" + "=" * 60)
    print("示例4: 数字化孪生看板")
    print("=" * 60)
    
    dashboard = DigitalTwinDashboard()
    
    print("\n生成完整看板报告...")
    report = dashboard.generate_dashboard_report()
    
    print(f"\n📊 报告摘要 (生成时间: {report['generated_at']})")
    
    print(f"\n【社区总体数据】")
    summary = report['summary']
    print(f"  总用户数: {summary['total_users']}")
    print(f"  本周活跃用户: {summary['active_users_weekly']}")
    print(f"  30天回收物品: {summary['total_items_30d']} 件")
    print(f"  30天累计积分: {summary['total_points_30d']:.1f} 分")
    print(f"  碳减排量: {summary['carbon_reduction_kg']:.1f} 公斤")
    print(f"  相当于种树: {summary['trees_equivalent']} 棵")
    print(f"  节约水资源: {summary['water_saved_liters']:.1f} 升")
    
    print(f"\n【时间周期对比】")
    periods = report['time_periods']
    for period, data in periods.items():
        print(f"  {period.upper()}:")
        print(f"    回收物品: {data['items']} 件")
        print(f"    获得积分: {data['points']:.1f} 分")
        print(f"    活跃用户: {data['users']} 人")
    
    print(f"\n【每日趋势 (最近7天)】")
    daily = report.get('daily_trend', {})
    daily_data = daily.get('daily_data', [])
    
    for day_data in daily_data:
        date_str = day_data.get('date', 'N/A')
        items = day_data.get('items', 0)
        points = day_data.get('points', 0)
        users = day_data.get('users', 0)
        print(f"  {date_str}: {items:3} 件, {points:6.1f} 分, {users:2} 用户")
    
    print(f"\n【垃圾类型分布】")
    distribution = report.get('waste_distribution', {})
    dist_data = distribution.get('distribution', [])
    
    for item in dist_data:
        waste_type = item.get('type', 'unknown')
        count = item.get('count', 0)
        percentage = item.get('percentage', 0)
        print(f"  {waste_type}: {count} 件 ({percentage:.1f}%)")
    
    print(f"\n【活跃时段分析】")
    hourly = report.get('hourly_pattern', {})
    print(f"  峰值时段: {hourly.get('peak_hour', 0)}:00")
    print(f"  峰值数量: {hourly.get('peak_count', 0)} 件")
    
    print(f"\n【排行榜 (Top 5)】")
    top_users = report.get('top_users', [])
    
    for i, user in enumerate(top_users[:5], 1):
        print(f"  #{i}: 用户 {user.get('user_id', 'N/A')}")
        print(f"      积分: {user.get('total_points', 0):.1f} 分")
        print(f"      等级: Lv.{user.get('level', 1)}")
        print(f"      回收: {user.get('total_items_recycled', 0)} 件")
    
    export_path = "dashboard_report.json"
    dashboard.export_dashboard_data(export_path, format='json')
    print(f"\n报告已导出到: {export_path}")
    
    config = dashboard.get_streamlit_dashboard_config()
    print(f"\nStreamlit看板配置:")
    print(f"  标题: {config.get('title', 'N/A')}")
    print(f"  副标题: {config.get('subtitle', 'N/A')}")
    print(f"  指标数量: {len(config.get('metrics', []))}")
    print(f"  图表数量: {len(config.get('charts', []))}")
    
    return dashboard


def example_object_tracking():
    """示例5: 视觉追踪模块"""
    print("\n" + "=" * 60)
    print("示例5: 视觉追踪与回收动线优化")
    print("=" * 60)
    
    tracker = ObjectTracker()
    
    print("\n回收区域配置:")
    zones = tracker.get_zone_status()
    for zone_id, zone_info in zones.items():
        print(f"  {zone_info['name']}:")
        print(f"    类型: {zone_info['type']}")
        print(f"    状态: {zone_info['current_count']}/{zone_info['capacity']}")
        print(f"    填充率: {zone_info['fill_percentage']:.1f}%")
        print(f"    描述: {zone_info['description']}")
    
    print("\n模拟追踪场景...")
    
    test_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    
    test_objects = [
        (100, 100, 80, 120, "塑料瓶", 0.92, "plastic", 12.0),
        (400, 200, 60, 80, "铝罐", 0.88, "metal", 15.0),
    ]
    
    print("\n开始追踪对象:")
    for i, (x, y, w, h, name, conf, waste_type, points) in enumerate(test_objects):
        obj_id = tracker.start_tracking(
            frame=test_frame,
            bbox=(x, y, w, h),
            class_name=name,
            confidence=conf,
            waste_type=waste_type,
            carbon_points=points
        )
        print(f"  对象ID: {obj_id} - {name} ({waste_type})")
    
    print(f"\n模拟帧更新 (10帧)...")
    for i in range(10):
        objects = tracker.update(test_frame)
    
    print(f"\n追踪状态:")
    active = tracker.get_active_objects()
    disposed = tracker.get_disposed_objects()
    print(f"  活跃对象: {len(active)}")
    print(f"  已投放对象: {len(disposed)}")
    
    print(f"\n统计信息:")
    stats = tracker.get_statistics()
    print(f"  总帧数: {stats['frame_count']}")
    print(f"  活跃对象: {stats['active_objects']}")
    print(f"  已投放: {stats['disposed_objects']}")
    print(f"  总投放事件: {stats['total_disposal_events']}")
    print(f"  正确投放: {stats['correct_disposal']}")
    print(f"  错误投放: {stats['incorrect_disposal']}")
    print(f"  正确率: {stats['correct_rate_percentage']:.1f}%")
    
    print(f"\n按类型统计:")
    by_type = stats.get('by_type', {})
    for waste_type, data in by_type.items():
        print(f"  {waste_type}: {data['count']} 件, {data['total_points']:.1f} 分")
    
    output_path = "tracking_data.json"
    tracker.save_tracking_data(output_path)
    print(f"\n追踪数据已保存到: {output_path}")
    
    return tracker


def main():
    """运行所有示例"""
    print("\n" + "=" * 60)
    print("🌱 绿色足迹系统 - 完整示例演示")
    print("=" * 60)
    
    print("""
本演示将展示系统的所有核心功能:
1. 图像识别与垃圾分类 (YOLOv11)
2. 碳积分管理与用户激励
3. LLM多模态智能交互
4. 视觉追踪与回收动线优化
5. 数字化孪生数据看板
""")
    
    example_image_classification()
    example_carbon_points()
    example_llm_interaction()
    example_object_tracking()
    example_dashboard()
    
    print("\n" + "=" * 60)
    print("✅ 所有示例运行完成!")
    print("=" * 60)
    print("""
生成的文件:
- dashboard_report.json - 数据看板报告
- tracking_data.json - 视觉追踪数据

下一步:
1. 安装依赖: pip install -r requirements.txt
2. 运行主程序: python main.py
3. 使用实时检测: python main.py --mode realtime
4. 查看数据看板: python main.py --mode dashboard
""")


if __name__ == "__main__":
    main()
