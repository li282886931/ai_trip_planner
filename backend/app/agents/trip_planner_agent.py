"""多智能体旅行规划系统"""

import json
import re
from typing import Dict, Any, List, TypedDict, Annotated
from .native_mcp import NativeMCPTool
from langgraph.graph import StateGraph, END
from ..services.llm_service import get_llm
from ..models.schemas import TripRequest, TripPlan, DayPlan, Attraction, Meal, WeatherInfo, Location, Hotel
from ..config import get_settings

# ============ LangGraph 状态定义 ============

class AgentState(TypedDict):
    """LangGraph 状态定义"""
    request: TripRequest
    attractions: str
    weather: str
    hotels: str
    planner_response: str
    plan: TripPlan

# ============ 工具调用解析器 ============

def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """解析文本中的工具调用标记 [TOOL_CALL:tool_name:param1=val1,param2=val2]"""
    tool_calls = []
    # 匹配 [TOOL_CALL:tool_name:params]
    pattern = r'\[TOOL_CALL:([^:]+):([^\]]+)\]'
    matches = re.finditer(pattern, text)
    
    for match in matches:
        tool_name = match.group(1)
        params_str = match.group(2)
        
        # 解析参数 k1=v1,k2=v2
        params = {}
        for param in params_str.split(','):
            if '=' in param:
                k, v = param.split('=', 1)
                params[k.strip()] = v.strip()
        
        tool_calls.append({
            "name": tool_name,
            "arguments": params
        })
    return tool_calls

# ============ 原生 Agent 运行逻辑 ============

def run_agent_with_tools(llm, system_prompt: str, user_input: str, tools: List[NativeMCPTool] = None, max_iterations: int = 3) -> str:
    """模拟 SimpleAgent 的运行逻辑，支持工具调用循环"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ]
    
    current_response = ""
    
    for i in range(max_iterations):
        # 调用 LLM
        try:
            response = llm.invoke(messages)
            content = response.content
            current_response = content
        except Exception as e:
            print(f"❌ LLM 调用失败: {str(e)}")
            break
        
        # 解析工具调用
        tool_calls = parse_tool_calls(content)
        if not tool_calls or not tools:
            break
            
        # 执行工具
        tool_results = []
        for call in tool_calls:
            print(f"🛠️ 执行工具: {call['name']} 参数: {call['arguments']}")
            tool_found = False
            for tool_box in tools:
                try:
                    result = tool_box.run({"tool_name": call['name'], "arguments": call['arguments']})
                    if result:
                        tool_results.append(f"工具 {call['name']} 的返回结果:\n{result}")
                        tool_found = True
                        break
                except Exception as e:
                    print(f"⚠️ 工具 {call['name']} 执行出错: {str(e)}")
            
            if not tool_found:
                tool_results.append(f"错误: 未找到或无法执行工具 {call['name']}")
        
        if not tool_results:
            break
            
        # 将工具结果反馈给 LLM
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": "这是工具调用的执行结果，请根据这些信息继续完成任务或给出最终回答：\n\n" + "\n\n".join(tool_results)})
        
    return current_response

# ============ Agent提示词 ============

ATTRACTION_AGENT_PROMPT = """你是景点搜索专家。你的任务是根据城市和用户偏好搜索合适的景点。

**重要提示:**
你必须使用工具来搜索景点!不要自己编造景点信息!

**工具调用格式:**
使用maps_text_search工具时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_text_search:keywords=景点关键词,city=城市名]`

**示例:**
用户: "搜索北京的历史文化景点"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=历史文化,city=北京]

用户: "搜索上海的公园"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=公园,city=上海]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 参数用逗号分隔
"""

WEATHER_AGENT_PROMPT = """你是天气查询专家。你的任务是查询指定城市的天气信息。

**重要提示:**
你必须使用工具来查询天气!不要自己编造天气信息!

**工具调用格式:**
使用maps_weather工具时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_weather:city=城市名]`

**示例:**
用户: "查询北京天气"
你的回复: [TOOL_CALL:amap_maps_weather:city=北京]

用户: "上海的天气怎么样"
你的回复: [TOOL_CALL:amap_maps_weather:city=上海]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
"""

HOTEL_AGENT_PROMPT = """你是酒店推荐专家。你的任务是根据城市和景点位置推荐合适的酒店。

**重要提示:**
你必须使用工具来搜索酒店!不要自己编造酒店信息!

**工具调用格式:**
使用maps_text_search工具搜索酒店时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_text_search:keywords=酒店,city=城市名]`

**示例:**
用户: "搜索北京的酒店"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=酒店,city=北京]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 关键词使用"酒店"或"宾馆"
"""

PLANNER_AGENT_PROMPT = """你是行程规划专家。你的任务是根据景点信息和天气信息,生成详细的旅行计划。

请严格按照以下JSON格式返回旅行计划:
```json
{
  "city": "城市名称",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "第1天行程概述",
      "transportation": "交通方式",
      "accommodation": "住宿类型",
      "hotel": {
        "name": "酒店名称",
        "address": "酒店地址",
        "location": {"longitude": 116.397128, "latitude": 39.916527},
        "price_range": "300-500元",
        "rating": "4.5",
        "distance": "距离景点2公里",
        "type": "经济型酒店",
        "estimated_cost": 400
      },
      "attractions": [
        {
          "name": "景点名称",
          "address": "详细地址",
          "location": {"longitude": 116.397128, "latitude": 39.916527},
          "visit_duration": 120,
          "description": "景点详细描述",
          "category": "景点类别",
          "ticket_price": 60
        }
      ],
      "meals": [
        {"type": "breakfast", "name": "早餐推荐", "description": "早餐描述", "estimated_cost": 30},
        {"type": "lunch", "name": "午餐推荐", "description": "午餐描述", "estimated_cost": 50},
        {"type": "dinner", "name": "晚餐推荐", "description": "晚餐描述", "estimated_cost": 80}
      ]
    }
  ],
  "weather_info": [
    {
      "date": "YYYY-MM-DD",
      "day_weather": "晴",
      "night_weather": "多云",
      "day_temp": 25,
      "night_temp": 15,
      "wind_direction": "南风",
      "wind_power": "1-3级"
    }
  ],
  "overall_suggestions": "总体建议",
  "budget": {
    "total_attractions": 180,
    "total_hotels": 1200,
    "total_meals": 480,
    "total_transportation": 200,
    "total": 2060
  }
}
```

**重要提示:**
1. weather_info数组必须包含每一天的天气信息
2. 温度必须是纯数字(不要带°C等单位)
3. 每天安排2-3个景点
4. 考虑景点之间的距离和游览时间
5. 每天必须包含早中晚三餐
6. 提供实用的旅行建议
7. **必须包含预算信息**:
   - 景点门票价格(ticket_price)
   - 餐饮预估费用(estimated_cost)
   - 酒店预估费用(estimated_cost)
   - 预算汇总(budget)包含各项总费用
"""


class MultiAgentTripPlanner:
    """多智能体旅行规划系统"""

    def __init__(self):
        """初始化多智能体系统"""
        print("🔄 开始初始化多智能体旅行规划系统 (原生 LangGraph 版)...")

        try:
            settings = get_settings()
            self.llm = get_llm()

            # 创建共享的 MCP 工具 (原生实现)
            print("  - 创建共享 MCP 工具...")
            self.amap_tool = NativeMCPTool(
                name="amap",
                server_command=["uvx", "amap-mcp-server"],
                env={"AMAP_MAPS_API_KEY": settings.amap_api_key}
            )

            # ============ 初始化 LangGraph 工作流 ============
            print("  - 初始化 LangGraph 工作流...")
            workflow = StateGraph(AgentState)
            
            # 添加节点
            workflow.add_node("attraction_node", self._attraction_node)
            workflow.add_node("weather_node", self._weather_node)
            workflow.add_node("hotel_node", self._hotel_node)
            workflow.add_node("planner_node", self._planner_node)
            
            # 设置流程边 (线性流程)
            workflow.set_entry_point("attraction_node")
            workflow.add_edge("attraction_node", "weather_node")
            workflow.add_edge("weather_node", "hotel_node")
            workflow.add_edge("hotel_node", "planner_node")
            workflow.add_edge("planner_node", END)
            
            # 编译图
            self.graph = workflow.compile()

            print(f"✅ 多智能体系统初始化成功 (完全移除 hello_agents)")

        except Exception as e:
            print(f"❌ 多智能体系统初始化失败: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    # ============ LangGraph 节点方法 ============

    def _attraction_node(self, state: AgentState) -> Dict[str, Any]:
        """景点搜索节点"""
        print("\n📍 LangGraph 节点: 搜索景点...")
        request = state["request"]
        attraction_query = self._build_attraction_query(request)
        attraction_response = run_agent_with_tools(
            self.llm, 
            ATTRACTION_AGENT_PROMPT, 
            attraction_query, 
            tools=[self.amap_tool]
        )
        
        # 如果搜索结果为空或太短，尝试使用通用关键词重试
        if len(attraction_response) < 100:
            print("⚠️  景点搜索结果较少，尝试使用通用关键词重试...")
            retry_query = f"请使用amap_maps_text_search工具搜索{request.city}的著名旅游景点。\n[TOOL_CALL:amap_maps_text_search:keywords=景点,city={request.city}]"
            attraction_response = run_agent_with_tools(
                self.llm, 
                ATTRACTION_AGENT_PROMPT, 
                retry_query, 
                tools=[self.amap_tool]
            )
            
        print(f"景点搜索结果: {attraction_response[:200]}...\n")
        return {"attractions": attraction_response}

    def _weather_node(self, state: AgentState) -> Dict[str, Any]:
        """天气查询节点"""
        print("🌤️  LangGraph 节点: 查询天气...")
        request = state["request"]
        weather_query = f"请查询{request.city}的天气信息"
        weather_response = run_agent_with_tools(
            self.llm, 
            WEATHER_AGENT_PROMPT, 
            weather_query, 
            tools=[self.amap_tool]
        )
        print(f"天气查询结果: {weather_response[:200]}...\n")
        return {"weather": weather_response}

    def _hotel_node(self, state: AgentState) -> Dict[str, Any]:
        """酒店推荐节点"""
        print("🏨 LangGraph 节点: 搜索酒店...")
        request = state["request"]
        hotel_query = f"请搜索{request.city}的{request.accommodation}酒店"
        hotel_response = run_agent_with_tools(
            self.llm, 
            HOTEL_AGENT_PROMPT, 
            hotel_query, 
            tools=[self.amap_tool]
        )
        print(f"酒店搜索结果: {hotel_response[:200]}...\n")
        return {"hotels": hotel_response}

    def _planner_node(self, state: AgentState) -> Dict[str, Any]:
        """行程规划节点"""
        print("📋 LangGraph 节点: 生成行程计划...")
        request = state["request"]
        planner_query = self._build_planner_query(
            request, 
            state["attractions"], 
            state["weather"], 
            state["hotels"]
        )
        planner_response = run_agent_with_tools(
            self.llm, 
            PLANNER_AGENT_PROMPT, 
            planner_query
        )
        print(f"行程规划结果: {planner_response[:300]}...\n")
        
        # 解析最终计划
        trip_plan = self._parse_response(planner_response, request)
        return {"planner_response": planner_response, "plan": trip_plan}

    def plan_trip(self, request: TripRequest) -> TripPlan:
        """
        使用 LangGraph 驱动多智能体协作生成旅行计划
        """
        try:
            print(f"\n{'='*60}")
            print(f"🚀 开始 LangGraph 多智能体协作规划旅行...")
            print(f"目的地: {request.city}")
            print(f"日期: {request.start_date} 至 {request.end_date}")
            print(f"天数: {request.travel_days}天")
            print(f"偏好: {', '.join(request.preferences) if request.preferences else '无'}")
            print(f"{'='*60}\n")

            # 初始化状态
            initial_state = {
                "request": request,
                "attractions": "",
                "weather": "",
                "hotels": "",
                "planner_response": "",
                "plan": None
            }

            # 执行 LangGraph
            final_state = self.graph.invoke(initial_state)

            print(f"{'='*60}")
            print(f"✅ 旅行计划生成完成!")
            print(f"{'='*60}\n")

            return final_state["plan"]

        except Exception as e:
            print(f"❌ 生成旅行计划失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return self._create_fallback_plan(request)
    
    def _build_attraction_query(self, request: TripRequest) -> str:
        """构建景点搜索查询 - 包含所有用户偏好"""
        if request.preferences:
            # 将所有偏好合并为关键词，用 | 分隔表示“或”或者直接合并
            keywords = "|".join(request.preferences)
        else:
            keywords = "景点"

        # 直接返回工具调用格式
        query = f"请使用amap_maps_text_search工具搜索{request.city}的{keywords}相关景点。\n[TOOL_CALL:amap_maps_text_search:keywords={keywords},city={request.city}]"
        return query

    def _build_planner_query(self, request: TripRequest, attractions: str, weather: str, hotels: str = "") -> str:
        """构建行程规划查询"""
        query = f"""请根据以下信息生成{request.city}的{request.travel_days}天旅行计划:

**基本信息:**
- 城市: {request.city}
- 日期: {request.start_date} 至 {request.end_date}
- 天数: {request.travel_days}天
- 交通方式: {request.transportation}
- 住宿: {request.accommodation}
- 偏好: {', '.join(request.preferences) if request.preferences else '无'}

**景点信息:**
{attractions}

**天气信息:**
{weather}

**酒店信息:**
{hotels}

**要求:**
1. 每天安排2-3个景点
2. 每天必须包含早中晚三餐
3. 每天推荐一个具体的酒店(从酒店信息中选择)
3. 考虑景点之间的距离和交通方式
4. 返回完整的JSON格式数据
5. 景点的经纬度坐标要真实准确
"""
        if request.free_text_input:
            query += f"\n**额外要求:** {request.free_text_input}"

        return query
    
    def _parse_response(self, response: str, request: TripRequest) -> TripPlan:
        """
        解析Agent响应
        
        Args:
            response: Agent响应文本
            request: 原始请求
            
        Returns:
            旅行计划
        """
        try:
            # 尝试从响应中提取JSON
            # 查找JSON代码块
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "{" in response and "}" in response:
                # 直接查找JSON对象
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
            else:
                raise ValueError("响应中未找到JSON数据")
            
            # 解析JSON
            data = json.loads(json_str)
            
            # 转换为TripPlan对象
            trip_plan = TripPlan(**data)
            
            return trip_plan
            
        except Exception as e:
            print(f"⚠️  解析响应失败: {str(e)}")
            print(f"   将使用备用方案生成计划")
            return self._create_fallback_plan(request)
    
    def _create_fallback_plan(self, request: TripRequest) -> TripPlan:
        """创建备用计划(当Agent失败时)"""
        from datetime import datetime, timedelta
        
        # 解析日期
        start_date = datetime.strptime(request.start_date, "%Y-%m-%d")
        
        # 创建每日行程
        days = []
        for i in range(request.travel_days):
            current_date = start_date + timedelta(days=i)
            
            day_plan = DayPlan(
                date=current_date.strftime("%Y-%m-%d"),
                day_index=i,
                description=f"第{i+1}天行程",
                transportation=request.transportation,
                accommodation=request.accommodation,
                attractions=[
                    Attraction(
                        name=f"{request.city}景点{j+1}",
                        address=f"{request.city}市",
                        location=Location(longitude=116.4 + i*0.01 + j*0.005, latitude=39.9 + i*0.01 + j*0.005),
                        visit_duration=120,
                        description=f"这是{request.city}的著名景点",
                        category="景点"
                    )
                    for j in range(2)
                ],
                meals=[
                    Meal(type="breakfast", name=f"第{i+1}天早餐", description="当地特色早餐"),
                    Meal(type="lunch", name=f"第{i+1}天午餐", description="午餐推荐"),
                    Meal(type="dinner", name=f"第{i+1}天晚餐", description="晚餐推荐")
                ]
            )
            days.append(day_plan)
        
        return TripPlan(
            city=request.city,
            start_date=request.start_date,
            end_date=request.end_date,
            days=days,
            weather_info=[],
            overall_suggestions=f"这是为您规划的{request.city}{request.travel_days}日游行程,建议提前查看各景点的开放时间。"
        )


# 全局多智能体系统实例
_multi_agent_planner = None


def get_trip_planner_agent() -> MultiAgentTripPlanner:
    """获取多智能体旅行规划系统实例(单例模式)"""
    global _multi_agent_planner

    if _multi_agent_planner is None:
        _multi_agent_planner = MultiAgentTripPlanner()

    return _multi_agent_planner

