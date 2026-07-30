import json
import subprocess
import os
import asyncio
from typing import Dict, Any, List, Optional

class NativeMCPTool:
    """原生 MCP 工具实现，不依赖 hello_agents"""
    
    def __init__(self, name: str, server_command: List[str], env: Optional[Dict[str, str]] = None):
        self.name = name
        self.server_command = server_command
        self.env = os.environ.copy()
        if env:
            self.env.update(env)
        self._available_tools = []
        self._initialized = False

    async def _ensure_initialized(self):
        if self._initialized:
            return
        
        # 简单实现：通过 list_tools 获取工具列表
        # 这里使用 subprocess 同步调用 uvx list-tools 的方式或者模拟 JSON-RPC
        # 为了简化，我们假设我们知道有哪些工具，或者在第一次运行前先发现
        self._available_tools = await self._discover_tools()
        self._initialized = True

    async def _discover_tools(self) -> List[Dict[str, Any]]:
        """发现工具的简化实现"""
        # 实际上可以通过向进程发送 initialize 和 tools/list 请求来获取
        # 这里为了演示和兼容性，先返回一些已知的工具描述，或者尝试真正调用
        try:
            # 尝试运行 list_tools (假设服务器支持)
            return await self._call_mcp_method("tools/list", {})
        except Exception:
            # 回退：根据高德地图 MCP 的已知工具
            return [
                {"name": "maps_text_search", "description": "搜索地点"},
                {"name": "maps_weather", "description": "查询天气"},
                {"name": "maps_geo", "description": "地理编码"},
                {"name": "maps_direction_walking_by_address", "description": "步行路线规划"}
            ]

    async def _call_mcp_method(self, method: str, params: Dict[str, Any]) -> Any:
        """通过 JSON-RPC 调用 MCP 服务器"""
        # 这是一个简化的实现，直接运行一次命令并获取输出
        # 生产环境应该维持一个长连接进程
        cmd = self.server_command
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self.env
        )
        
        try:
            # 构造请求
            request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": method,
                "params": params
            }
            
            stdout, stderr = await process.communicate(input=json.dumps(request).encode())
            
            if stdout:
                response = json.loads(stdout.decode())
                if "result" in response:
                    return response["result"]
                elif "error" in response:
                    raise Exception(f"MCP Error: {response['error']}")
            
            if stderr:
                print(f"MCP Stderr: {stderr.decode()}")
                
            return None
        finally:
            if process.returncode is None:
                process.terminate()

    def run(self, parameters: Dict[str, Any]) -> str:
        """兼容原有 MCPTool.run 的接口"""
        action = parameters.get("action")
        tool_name = parameters.get("tool_name")
        arguments = parameters.get("arguments", {})
        
        if action == "call_tool" or (not action and tool_name):
            # 运行异步调用
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
            result = loop.run_until_complete(self._call_mcp_method("tools/call", {"name": tool_name, "arguments": arguments}))
            
            if result and "content" in result:
                # 提取文本内容
                texts = [item["text"] for item in result["content"] if item["type"] == "text"]
                return "\n".join(texts)
            return str(result)
        
        return "Unsupported action"

    def list_tools(self):
        return self._available_tools
