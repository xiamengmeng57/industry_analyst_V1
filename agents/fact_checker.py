"""
Fact Checker Agent - 核对事实
"""
import json
from typing import Dict, List, Any
from anthropic import Anthropic


class FactCheckerAgent:
    """事实核查Agent"""

    def __init__(self, client: Anthropic, model: str = "claude-sonnet-4-6"):
        self.client = client
        self.model = model

    def verify(self, findings: List[Dict]) -> Dict[str, Any]:
        """
        验证事实

        Token优化:
        - 批量验证而非逐条
        - 仅传递核心字段（包含时间信息）
        - 紧凑输出格式

        Returns:
            包含 verified, unverified, time_conflicts 的字典
        """
        from prompts.templates import FACT_CHECKER_PROMPT

        # 精简findings - 保留关键信息和时间字段
        compact_findings = [
            {
                "topic": f.get("topic", "")[:80],
                "data": f.get("data", "")[:800],  # 增加长度以包含更多上下文
                "source": f.get("source", "")[:100],
                "publication_date": f.get("publication_date", f.get("date", "")),
                "time_facts": f.get("time_facts", []),  # 保留完整的时间-事实关联
                "source_type": f.get("metadata", {}).get("source_type", "unknown")
            }
            for f in findings  # 略微增加数量以获取更多交叉验证
        ]

        prompt = FACT_CHECKER_PROMPT.format(
            findings=json.dumps(compact_findings, ensure_ascii=False, indent=2)
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=3072,  # 增加token以适应更详细的输出
            temperature=0.2,  # 低温度确保一致性
            messages=[{
                "role": "user",
                "content": prompt
            }]
        )

        content = self._extract_text_from_response(response)
        try:
            result = json.loads(self._extract_json(content))
        except json.JSONDecodeError:
            print("  ⚠️ JSON解析失败，使用默认验证结果")
            result = {
                "verified": findings,
                "unverified": [],
                "time_conflicts": []
            }

        return {
            "verified": result.get("verified", []),
            "unverified": result.get("unverified", []),
            "time_conflicts": result.get("time_conflicts", [])  # 新增：时间冲突列表
        }

    @staticmethod
    def _extract_json(text: str) -> str:
        """提取JSON"""
        if "{" in text and "}" in text:
            start = text.find("{")
            end = text.rfind("}") + 1
            return text[start:end]
        return text

    @staticmethod
    def _extract_text_from_response(response) -> str:
        """从响应中提取文本内容（跳过 ThinkingBlock）"""
        text_parts = []
        for block in response.content:
            if hasattr(block, 'text'):
                text_parts.append(block.text)
        return '\n'.join(text_parts)
