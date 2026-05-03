import os
import json
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from dotenv import load_dotenv


@dataclass
class InteractionResponse:
    text: str
    action: str
    confidence: float
    carbon_impact: Optional[float]
    recycling_suggestion: Optional[str]
    emotional_response: str


class LLMInterface:
    def __init__(self):
        load_dotenv()
        
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview")
        self.temperature = float(os.getenv("LLM_TEMPERATURE", 0.7))
        
        self.system_prompt = """你是一个智能垃圾分类与碳积分导视系统的AI助手。
你的职责是：
1. 帮助用户识别和分类垃圾
2. 提供详细的回收指导
3. 解释碳积分系统
4. 激励用户的环保行为
5. 回答关于环保和回收的问题

请用友好、鼓励的语气回复用户。"""
        
        self._client = None
    
    def _get_client(self):
        if self._client is None and self.api_key and self.api_key != "your-openai-api-key":
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                print("警告: openai库未安装，将使用模拟模式")
            except Exception as e:
                print(f"警告: 初始化OpenAI客户端失败: {e}")
        return self._client
    
    def generate_response(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        detected_objects: Optional[List[Dict]] = None
    ) -> InteractionResponse:
        client = self._get_client()
        
        if client is None:
            return self._simulate_response(user_input, context, detected_objects)
        
        try:
            messages = [
                {"role": "system", "content": self.system_prompt}
            ]
            
            if context:
                context_text = "\n".join([f"{k}: {v}" for k, v in context.items()])
                messages.append({"role": "system", "content": f"上下文信息:\n{context_text}"})
            
            if detected_objects:
                objects_text = json.dumps(detected_objects, ensure_ascii=False, indent=2)
                messages.append({"role": "system", "content": f"检测到的物体:\n{objects_text}"})
            
            messages.append({"role": "user", "content": user_input})
            
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=500
            )
            
            ai_response = response.choices[0].message.content
            
            return self._parse_llm_response(ai_response, detected_objects)
            
        except Exception as e:
            print(f"LLM调用错误: {e}")
            return self._simulate_response(user_input, context, detected_objects)
    
    def _parse_llm_response(
        self,
        response_text: str,
        detected_objects: Optional[List[Dict]]
    ) -> InteractionResponse:
        total_carbon = 0.0
        recycling_suggestion = ""
        
        if detected_objects:
            for obj in detected_objects:
                total_carbon += obj.get("carbon_points", 0)
            
            recycling_suggestion = "请将这些物品放入对应的垃圾桶"
        
        return InteractionResponse(
            text=response_text,
            action="guide" if detected_objects else "inform",
            confidence=0.9,
            carbon_impact=total_carbon if detected_objects else None,
            recycling_suggestion=recycling_suggestion if detected_objects else None,
            emotional_response="positive" if "感谢" in response_text or "太棒了" in response_text else "neutral"
        )
    
    def _simulate_response(
        self,
        user_input: str,
        context: Optional[Dict[str, Any]] = None,
        detected_objects: Optional[List[Dict]] = None
    ) -> InteractionResponse:
        if detected_objects and len(detected_objects) > 0:
            obj = detected_objects[0]
            total_carbon = sum(o.get("carbon_points", 0) for o in detected_objects)
            
            class_name = obj.get("class_name", "物品")
            waste_type = obj.get("waste_type", "other")
            guide = obj.get("recycling_guide", "请放入合适的垃圾桶")
            
            response_text = f"""太棒了！我检测到您有 {len(detected_objects)} 个物品需要分类。

📦 主要物品：{class_name}
🔍 垃圾类型：{waste_type}
💡 回收指导：{guide}

🟢 碳积分奖励：
- 本次可获得 +{total_carbon:.1f} 碳积分
- 继续保持环保行为，累计更多积分！

您还有其他问题吗？我可以为您提供更多环保建议。"""
            
            return InteractionResponse(
                text=response_text,
                action="guide",
                confidence=0.85,
                carbon_impact=total_carbon,
                recycling_suggestion=guide,
                emotional_response="positive"
            )
        
        if "碳积分" in user_input or "积分" in user_input:
            response_text = """🟢 关于碳积分系统：

碳积分是我们系统对您环保行为的奖励机制：

💰 积分获取：
- 正确分类垃圾：每种垃圾类型获得不同积分
- 塑料：×1.2倍
- 金属：×1.5倍
- 电子产品：×2.0倍（最高奖励）

🎁 积分用途：
- 兑换优惠券
- 参与环保活动
- 社区环保排名
- 兑换小礼品

继续保持环保行为，让我们一起为地球做出贡献！🌍"""
            return InteractionResponse(
                text=response_text,
                action="inform",
                confidence=0.9,
                carbon_impact=None,
                recycling_suggestion=None,
                emotional_response="positive"
            )
        
        if "怎么" in user_input or "如何" in user_input:
            response_text = """我可以帮您：

1️⃣ **垃圾分类识别** - 将物品放在摄像头前，我会帮您识别并指导分类
2️⃣ **碳积分查询** - 了解您的积分余额和历史记录
3️⃣ **回收指导** - 获取各类垃圾的详细回收方法
4️⃣ **环保建议** - 获取环保生活小贴士
5️⃣ **社区贡献** - 查看您所在社区的环保数据

您现在想进行什么操作呢？"""
            return InteractionResponse(
                text=response_text,
                action="inform",
                confidence=0.85,
                carbon_impact=None,
                recycling_suggestion=None,
                emotional_response="helpful"
            )
        
        response_text = """您好！我是您的智能环保助手 🌱

我可以帮您：
- 📷 识别和分类垃圾
- 💰 管理碳积分
- 💡 提供回收指导
- 🌍 了解环保知识

请告诉我您需要什么帮助，或者将物品放在摄像头前让我识别！"""
        
        return InteractionResponse(
            text=response_text,
            action="greet",
            confidence=0.8,
            carbon_impact=None,
            recycling_suggestion=None,
            emotional_response="friendly"
        )
    
    def generate_recycling_guide(
        self,
        waste_type: str,
        item_description: str
    ) -> str:
        guides = {
            "plastic": f"""♻️ 塑料回收指南：

您的{item_description}属于塑料制品，请：

1. 清洁物品，去除残留物
2. 压扁以节省空间
3. 放入【可回收塑料】垃圾桶

💡 环保小贴士：
- 塑料需要数百年才能降解
- 正确回收可减少海洋污染
- 每次回收可节省约0.5升石油""",
            
            "paper": f"""♻️ 纸张回收指南：

您的{item_description}属于纸制品，请：

1. 保持干燥，避免油污
2. 堆叠整齐，方便运输
3. 放入【可回收纸张】垃圾桶

💡 环保小贴士：
- 回收1吨纸可节约17棵树
- 造纸是高耗能行业
- 双面打印减少纸张使用""",
            
            "metal": f"""♻️ 金属回收指南：

您的{item_description}属于金属制品，请：

1. 清空内容物
2. 压扁罐子（如适用）
3. 放入【金属】垃圾桶或专门回收点

💡 环保小贴士：
- 金属可无限次循环利用
- 回收铝罐节省95%能源
- 正确回收减少采矿需求""",
            
            "glass": f"""♻️ 玻璃回收指南：

您的{item_description}属于玻璃制品，请：

1. 清洗干净
2. 去除瓶盖（金属盖单独回收）
3. 小心放入【玻璃】垃圾桶

💡 环保小贴士：
- 玻璃可100%循环利用
- 回收玻璃减少采矿
- 玻璃制品易碎，请小心处理""",
            
            "organic": f"""♻️ 厨余垃圾指南：

您的{item_description}属于厨余/有机垃圾，请：

1. 沥干水分
2. 放入专用厨余垃圾桶
3. 可考虑堆肥

💡 环保小贴士：
- 厨余垃圾可转化为肥料
- 减少填埋产生的甲烷
- 堆肥改善土壤质量""",
            
            "electronic": f"""♻️ 电子废弃物指南：

您的{item_description}属于电子废弃物，请注意：

⚠️ 这是特殊垃圾，不能放入普通垃圾桶！

正确做法：
1. 送到专门的电子废弃物回收点
2. 参加厂商回收计划
3. 联系当地环保部门

💡 环保小贴士：
- 电子垃圾含有重金属
- 不当处理污染土壤和水源
- 可回收珍贵金属资源""",
            
            "hazardous": f"""♻️ 有害垃圾指南：

您的{item_description}属于有害垃圾，请注意安全处理：

⚠️ 危险！需要特殊处理！

处理方法：
1. 保持原包装，防止泄漏
2. 送到专门的有害垃圾收集点
3. 咨询当地环保部门

💡 环保小贴士：
- 有害垃圾污染环境
- 正确处理保护生态
- 减少使用有害化学品""",
            
            "other": f"""♻️ 其他垃圾指南：

您的{item_description}暂时归类为其他垃圾。

建议：
1. 放入【其他】垃圾桶
2. 如不确定，可咨询专业人员
3. 考虑是否可以减少使用

💡 环保小贴士：
- 减少垃圾从源头开始
- 重复使用比回收更好
- 拒绝一次性用品"""
        }
        
        return guides.get(waste_type, guides["other"])
    
    def generate_carbon_report(self, user_stats: Dict) -> str:
        total_points = user_stats.get("total_carbon_points", 0)
        items_recycled = user_stats.get("items_recycled", 0)
        by_type = user_stats.get("by_type", {})
        
        type_summary = ""
        for waste_type, data in by_type.items():
            type_summary += f"  - {waste_type}: {data['count']}件, +{data['total_carbon_points']:.1f}积分\n"
        
        report = f"""🟢 您的碳积分报告

📊 总体数据：
- 累计碳积分：{total_points:.1f} 分
- 回收物品数量：{items_recycled} 件

📦 分类统计：
{type_summary}

🌍 环保贡献：
- 相当于种植了 {int(total_points / 10)} 棵树
- 减少了约 {total_points * 0.1:.1f} 公斤碳排放
- 节约了约 {total_points * 0.5:.1f} 升水资源

🎯 继续保持，让我们一起为地球做出更多贡献！

您的环保行为正在改变世界 🌱"""
        
        return report
