#!/usr/bin/env python3
"""
绿色足迹 - 智能垃圾分类与碳积分导视系统
===========================================
结合边缘视觉、轻量化深度学习模型（YOLOv11）与大语言模型（LLM），
在边缘计算设备上实现对复杂废弃物的实时精准识别与分类引导。

核心模块：
1. 视觉识别模块 - YOLOv11垃圾分类
2. 多模态交互模块 - LLM智能交互
3. 碳积分管理系统 - 个人碳积分计算与激励
4. 视觉追踪模块 - 优化回收动线
5. 数字化孪生看板 - 社区数据可视化
"""

import os
import sys
import cv2
import numpy as np
from typing import Optional, Dict, Any, List
from datetime import datetime
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.vision.yolo_classifier import WasteClassifier, DetectionResult
from src.llm.interaction_manager import LLMInterface, InteractionResponse
from src.carbon.points_manager import CarbonPointsManager, CarbonTransaction, UserCarbonProfile
from src.tracking.object_tracker import ObjectTracker, TrackedObject
from src.dashboard.digital_twin import DigitalTwinDashboard, CommunityStats


load_dotenv()


class GreenFootprintSystem:
    """绿色足迹智能垃圾分类与碳积分导视系统主类"""
    
    def __init__(
        self,
        use_llm: bool = True,
        use_tracking: bool = True,
        use_dashboard: bool = True
    ):
        print("=" * 60)
        print("🌱 绿色足迹 - 智能垃圾分类与碳积分导视系统")
        print("=" * 60)
        
        self.classifier = WasteClassifier()
        print(f"✓ 视觉识别模块已初始化")
        
        self.llm_interface = LLMInterface() if use_llm else None
        if use_llm:
            print(f"✓ 多模态交互模块已初始化")
        
        self.carbon_manager = CarbonPointsManager()
        print(f"✓ 碳积分管理系统已初始化")
        
        self.object_tracker = ObjectTracker() if use_tracking else None
        if use_tracking:
            print(f"✓ 视觉追踪模块已初始化")
        
        self.dashboard = DigitalTwinDashboard() if use_dashboard else None
        if use_dashboard:
            print(f"✓ 数字化孪生看板已初始化")
        
        self.current_user_id: Optional[str] = None
        self.session_stats: Dict[str, Any] = {
            "detections": 0,
            "disposals": 0,
            "total_points": 0.0,
            "start_time": datetime.now()
        }
        
        print("\n系统初始化完成！\n")
    
    def set_current_user(self, user_id: str) -> UserCarbonProfile:
        """设置当前用户"""
        self.current_user_id = user_id
        
        profile = self.carbon_manager.get_user_profile(user_id)
        
        if profile:
            print(f"\n👋 欢迎回来, 用户 {user_id}!")
            print(f"   等级: {profile.get_level_name()} (Lv.{profile.level})")
            print(f"   累计积分: {profile.total_points:.1f}")
            print(f"   回收物品: {profile.total_items_recycled} 件")
        else:
            print(f"\n🌟 新用户注册: {user_id}")
            print("   开始您的环保之旅吧！")
        
        return profile
    
    def process_image(
        self,
        image: np.ndarray,
        user_id: Optional[str] = None,
        location: Optional[str] = None
    ) -> Dict[str, Any]:
        """处理单张图像进行垃圾分类"""
        if user_id:
            self.set_current_user(user_id)
        
        detections = self.classifier.detect_from_image(image)
        
        if len(detections) == 0:
            return {
                "success": False,
                "message": "未检测到任何物体",
                "detections": [],
                "points_earned": 0.0
            }
        
        self.session_stats["detections"] += len(detections)
        
        stats = self.classifier.get_statistics(detections)
        total_points = stats["total_carbon_points"]
        
        transactions = []
        if self.current_user_id:
            for detection in detections:
                transaction = self.carbon_manager.add_points(
                    user_id=self.current_user_id,
                    waste_type=detection.waste_type,
                    item_description=detection.class_name,
                    confidence=detection.confidence,
                    location=location
                )
                transactions.append({
                    "transaction_id": transaction.id,
                    "points": transaction.points,
                    "waste_type": transaction.waste_type,
                    "item": transaction.item_description
                })
            
            self.session_stats["total_points"] += total_points
        
        visualized_image = self.classifier.visualize_detection(
            image.copy(), 
            detections
        )
        
        llm_response = None
        if self.llm_interface:
            detected_objects_list = [
                {
                    "class_name": d.class_name,
                    "waste_type": d.waste_type,
                    "confidence": d.confidence,
                    "carbon_points": d.carbon_points,
                    "recycling_guide": d.recycling_guide
                }
                for d in detections
            ]
            
            llm_response = self.llm_interface.generate_response(
                user_input="请分析这些物品并提供指导",
                detected_objects=detected_objects_list
            )
        
        return {
            "success": True,
            "detections": [
                {
                    "class_name": d.class_name,
                    "waste_type": d.waste_type,
                    "confidence": d.confidence,
                    "carbon_points": d.carbon_points,
                    "recycling_guide": d.recycling_guide,
                    "bbox": d.bbox
                }
                for d in detections
            ],
            "statistics": stats,
            "total_points_earned": total_points,
            "transactions": transactions,
            "visualized_image": visualized_image,
            "llm_interaction": llm_response.text if llm_response else None,
            "timestamp": datetime.now().isoformat()
        }
    
    def process_image_file(
        self,
        file_path: str,
        user_id: Optional[str] = None,
        location: Optional[str] = None
    ) -> Dict[str, Any]:
        """处理图像文件"""
        image = cv2.imread(file_path)
        if image is None:
            raise ValueError(f"无法读取图像文件: {file_path}")
        
        return self.process_image(image, user_id, location)
    
    def start_real_time_detection(
        self,
        camera_id: int = 0,
        user_id: Optional[str] = None,
        show_visualization: bool = True
    ):
        """启动实时摄像头检测"""
        if user_id:
            self.set_current_user(user_id)
        
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头: {camera_id}")
        
        print("\n📹 实时检测已启动")
        print("   按 'q' 键退出")
        print("   按 'c' 键捕获当前帧并积分\n")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            detections = self.classifier.detect_from_image(frame)
            
            output_frame = frame.copy()
            
            if self.object_tracker:
                output_frame = self.object_tracker.visualize(output_frame)
            
            if len(detections) > 0:
                output_frame = self.classifier.visualize_detection(
                    output_frame, detections
                )
                
                stats = self.classifier.get_statistics(detections)
                cv2.putText(
                    output_frame,
                    f"检测到: {stats['count']} 个物体 | 积分: +{stats['total_carbon_points']:.1f}",
                    (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
            
            cv2.putText(
                output_frame,
                f"帧: {frame_count} | 用户: {self.current_user_id or '未登录'}",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )
            
            if show_visualization:
                cv2.imshow("绿色足迹 - 实时检测", output_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n退出实时检测...")
                break
            
            if key == ord('c') and len(detections) > 0 and self.current_user_id:
                for detection in detections:
                    self.carbon_manager.add_points(
                        user_id=self.current_user_id,
                        waste_type=detection.waste_type,
                        item_description=detection.class_name,
                        confidence=detection.confidence
                    )
                    self.session_stats["disposals"] += 1
                    self.session_stats["total_points"] += detection.carbon_points
                
                print(f"✓ 已确认回收，获得 {sum(d.carbon_points for d in detections):.1f} 积分")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n📊 本次会话统计:")
        print(f"   检测帧数: {frame_count}")
        print(f"   回收物品: {self.session_stats['disposals']} 件")
        print(f"   获得积分: {self.session_stats['total_points']:.1f}")
    
    def chat_with_assistant(
        self,
        user_message: str,
        context: Optional[Dict] = None
    ) -> str:
        """与AI助手对话"""
        if not self.llm_interface:
            return "抱歉，LLM模块未启用。"
        
        response = self.llm_interface.generate_response(
            user_input=user_message,
            context=context
        )
        
        return response.text
    
    def get_user_profile(self, user_id: Optional[str] = None) -> Optional[UserCarbonProfile]:
        """获取用户资料"""
        target_user = user_id or self.current_user_id
        if not target_user:
            return None
        
        return self.carbon_manager.get_user_profile(target_user)
    
    def get_transaction_history(
        self,
        user_id: Optional[str] = None,
        limit: int = 20
    ) -> List[CarbonTransaction]:
        """获取交易历史"""
        target_user = user_id or self.current_user_id
        if not target_user:
            return []
        
        return self.carbon_manager.get_transaction_history(target_user, limit)
    
    def get_dashboard_report(self) -> Dict[str, Any]:
        """获取看板报告"""
        if not self.dashboard:
            return {"error": "看板模块未启用"}
        
        return self.dashboard.generate_dashboard_report()
    
    def print_session_summary(self):
        """打印会话摘要"""
        print("\n" + "=" * 60)
        print("📊 会话摘要")
        print("=" * 60)
        
        duration = datetime.now() - self.session_stats["start_time"]
        
        print(f"会话时长: {duration.total_seconds():.1f} 秒")
        print(f"检测次数: {self.session_stats['detections']}")
        print(f"回收物品: {self.session_stats['disposals']} 件")
        print(f"获得积分: {self.session_stats['total_points']:.1f}")
        
        if self.current_user_id:
            profile = self.get_user_profile()
            if profile:
                print(f"\n用户 {self.current_user_id} 当前状态:")
                print(f"  等级: {profile.get_level_name()} (Lv.{profile.level})")
                print(f"  总积分: {profile.total_points:.1f}")
                print(f"  总回收: {profile.total_items_recycled} 件")
                print(f"  连续天数: {profile.streak_days} 天")
        
        print("=" * 60)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="🌱 绿色足迹 - 智能垃圾分类与碳积分导视系统"
    )
    
    parser.add_argument(
        "--mode",
        choices=["interactive", "realtime", "image", "dashboard"],
        default="interactive",
        help="运行模式: interactive(交互), realtime(实时检测), image(图像处理), dashboard(数据看板)"
    )
    
    parser.add_argument(
        "--image",
        type=str,
        help="图像处理模式下的图像路径"
    )
    
    parser.add_argument(
        "--user",
        type=str,
        default="demo_user_001",
        help="用户ID"
    )
    
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="摄像头ID (默认: 0)"
    )
    
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="禁用LLM模块"
    )
    
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="禁用视觉追踪模块"
    )
    
    args = parser.parse_args()
    
    system = GreenFootprintSystem(
        use_llm=not args.no_llm,
        use_tracking=not args.no_tracking
    )
    
    system.set_current_user(args.user)
    
    try:
        if args.mode == "realtime":
            system.start_real_time_detection(
                camera_id=args.camera,
                user_id=args.user
            )
        
        elif args.mode == "image":
            if not args.image:
                print("错误: 图像处理模式需要提供 --image 参数")
                return
            
            result = system.process_image_file(
                file_path=args.image,
                user_id=args.user
            )
            
            if result["success"]:
                print(f"\n✅ 检测成功!")
                print(f"   检测到 {result['statistics']['count']} 个物体")
                print(f"   获得积分: +{result['total_points_earned']:.1f}")
                
                for det in result["detections"]:
                    print(f"\n   📦 {det['class_name']}")
                    print(f"      类型: {det['waste_type']}")
                    print(f"      置信度: {det['confidence']:.2f}")
                    print(f"      积分: +{det['carbon_points']:.1f}")
                    print(f"      指导: {det['recycling_guide']}")
                
                if result.get("llm_interaction"):
                    print(f"\n💬 AI助手回复:")
                    print(result["llm_interaction"])
                
                output_path = "output_detection.jpg"
                cv2.imwrite(output_path, result["visualized_image"])
                print(f"\n   可视化结果已保存: {output_path}")
            else:
                print(f"❌ {result['message']}")
        
        elif args.mode == "dashboard":
            report = system.get_dashboard_report()
            print(f"\n📊 数字化孪生看板报告")
            print(f"   生成时间: {report['generated_at']}")
            print("\n   摘要:")
            for key, value in report['summary'].items():
                print(f"      {key}: {value}")
            
            print("\n   时间周期对比:")
            for period, data in report['time_periods'].items():
                print(f"      {period}:")
                print(f"         物品: {data['items']} 件")
                print(f"         积分: {data['points']:.1f}")
                print(f"         用户: {data['users']} 人")
        
        else:
            print("\n💬 交互模式已启动")
            print("   输入 'quit' 或 'exit' 退出")
            print("   输入 'help' 查看帮助")
            print("   输入 'stats' 查看统计")
            print("   输入 'history' 查看历史")
            print("   输入 'dashboard' 查看看板")
            print()
            
            while True:
                try:
                    user_input = input("您: ").strip()
                    
                    if user_input.lower() in ['quit', 'exit', 'q']:
                        break
                    
                    elif user_input.lower() == 'help':
                        print("\n📖 可用命令:")
                        print("   help     - 显示此帮助")
                        print("   stats    - 显示当前用户统计")
                        print("   history  - 显示交易历史")
                        print("   dashboard- 显示数据看板")
                        print("   quit     - 退出系统")
                        print("\n   也可以直接输入问题与AI助手对话")
                    
                    elif user_input.lower() == 'stats':
                        profile = system.get_user_profile()
                        if profile:
                            print(f"\n👤 用户 {profile.user_id}")
                            print(f"   等级: {profile.get_level_name()} (Lv.{profile.level})")
                            print(f"   总积分: {profile.total_points:.1f}")
                            print(f"   总回收: {profile.total_items_recycled} 件")
                            print(f"   连续天数: {profile.streak_days} 天")
                            if profile.achievements:
                                print(f"   成就: {', '.join(profile.achievements)}")
                        else:
                            print("   未找到用户资料")
                    
                    elif user_input.lower() == 'history':
                        history = system.get_transaction_history(limit=10)
                        if history:
                            print(f"\n📜 最近交易记录:")
                            for trans in history:
                                points_str = f"+{trans.points:.1f}" if trans.points > 0 else f"{trans.points:.1f}"
                                print(f"   [{trans.timestamp.strftime('%H:%M:%S')}] {points_str} 分 - {trans.item_description}")
                        else:
                            print("   暂无交易记录")
                    
                    elif user_input.lower() == 'dashboard':
                        report = system.get_dashboard_report()
                        print(f"\n📊 数据看板摘要:")
                        print(f"   总用户: {report['summary']['total_users']}")
                        print(f"   本周活跃: {report['summary']['active_users_weekly']}")
                        print(f"   30天回收: {report['summary']['total_items_30d']} 件")
                        print(f"   30天积分: {report['summary']['total_points_30d']:.1f}")
                        print(f"   碳减排: {report['summary']['carbon_reduction_kg']:.1f} 公斤")
                        print(f"   相当于: {report['summary']['trees_equivalent']} 棵树")
                    
                    else:
                        response = system.chat_with_assistant(user_input)
                        print(f"\n🤖 AI助手: {response}")
                        
                except KeyboardInterrupt:
                    print("\n\n检测到中断，正在退出...")
                    break
                except Exception as e:
                    print(f"错误: {e}")
    
    except KeyboardInterrupt:
        print("\n\n检测到中断，正在退出...")
    
    system.print_session_summary()
    print("\n感谢使用绿色足迹系统！🌱")


if __name__ == "__main__":
    main()
