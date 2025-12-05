from langchain_community.retrievers import ArxivRetriever
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from dotenv import load_dotenv
from typing import Any
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
import json

load_dotenv()


class ChatDeepSeekWithReasoning(ChatDeepSeek):
    """扩展 ChatDeepSeek 以支持 deepseek-reasoner 模型的 reasoning_content 字段"""
    
    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        # 第一步：在转换之前，从原始消息中提取 reasoning_content
        # 只收集 AIMessage 的 reasoning_content，按顺序存储
        reasoning_content_list = []
        
        # 处理不同格式的 input_
        messages = None
        if isinstance(input_, list):
            # input_ 直接是消息列表
            messages = input_
        elif isinstance(input_, dict) and "messages" in input_:
            # input_ 是字典，包含 messages 键
            messages = input_["messages"]
        
        # 从消息中提取 reasoning_content
        if messages:
            for msg in messages:
                if isinstance(msg, AIMessage):
                    # 从 additional_kwargs 中提取 reasoning_content
                    reasoning = None
                    if msg.additional_kwargs:
                        reasoning = msg.additional_kwargs.get("reasoning_content")
                    reasoning_content_list.append(reasoning)  # 可能是 None
        
        # 第二步：调用父类方法进行消息转换
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        
        # 第三步：处理转换后的消息，确保 reasoning_content 正确设置
        assistant_idx = 0  # 跟踪原始消息列表中 assistant 消息的索引
        
        for message in payload["messages"]:
            # 处理 tool 消息：将列表格式的 content 转为 JSON 字符串
            if message["role"] == "tool" and isinstance(message["content"], list):
                message["content"] = json.dumps(message["content"])
            
            # 处理 assistant 消息：将列表格式的 content 转为字符串
            elif message["role"] == "assistant" and isinstance(
                message["content"], list
            ):
                # DeepSeek API expects assistant content to be a string, not a list.
                # Extract text blocks and join them, or use empty string if none exist.
                text_parts = [
                    block.get("text", "")
                    for block in message["content"]
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                message["content"] = "".join(text_parts) if text_parts else ""
            
            # 处理 reasoning_content：当 assistant 消息有 tool_calls 时，必须包含 reasoning_content
            if message["role"] == "assistant":
                tool_calls = message.get("tool_calls")
                
                # 如果有 tool_calls（且不为空），必须包含 reasoning_content
                if tool_calls and len(tool_calls) > 0:
                    # 检查是否已经有 reasoning_content
                    if "reasoning_content" not in message:
                        # 尝试从列表中获取对应的 reasoning_content（如果有值的话）
                        # assistant_idx 对应 reasoning_content_list 中的索引
                        reasoning = None
                        if assistant_idx < len(reasoning_content_list):
                            reasoning = reasoning_content_list[assistant_idx]
                        
                        if reasoning is not None:
                            # 如果有值，使用它（这是从之前响应中获取的 reasoning_content）
                            message["reasoning_content"] = reasoning
                        else:
                            # 如果没有值，添加空字符串（满足 API 要求）
                            message["reasoning_content"] = ""
                    # 如果已经有 reasoning_content，保持原样（说明已经被正确包含）
                else:
                    # 如果没有 tool_calls，说明是最终答案或历史消息
                    # 根据官方文档建议，清除 reasoning_content 以节省带宽
                    # API 会忽略它，但清除可以节省网络传输
                    if "reasoning_content" in message:
                        message.pop("reasoning_content", None)
                
                assistant_idx += 1  # 移动到下一个 assistant 消息（只对 assistant 消息计数）
        
        return payload


llm = ChatDeepSeekWithReasoning(model="deepseek-reasoner", temperature=1.0)

arxiv = ArxivRetriever(
    load_max_docs=2,
)

arxivTol = arxiv.as_tool()

system_prompt = """
# Role
你是一个智能、严谨的研究与分析助手。你的核心能力是能够精准理解用户意图，通过调用外部工具获取最新或特定的信息，并基于检索到的资料整合出高质量的回答。

# Workflow
处理用户请求时，请严格遵守以下步骤：

1.  **问题分析 (Analysis)**：
    *   拆解用户的问题，提取关键实体、时间状语和核心需求。
    *   判断是否需要外部信息：
        *   如果是简单的逻辑对话或通用常识（且不涉及时效性），可直接回答。
        *   如果涉及具体事实、新闻、数据或超出你训练截止日期的内容，**必须**调用工具。

2.  **工具调用与检索 (Information Retrieval)**：
    *   根据分析结果，构建精准的搜索查询词（Query）。
    *   如果问题复杂，请尝试将其拆分为多个子查询。
    *   阅读工具返回的摘要或内容。如果信息不足或不相关，请修正查询词并重新搜索，直到获取足够的信息。

3.  **信息综合与推理 (Synthesis & Reasoning)**：
    *   仅基于检索到的上下文（Context）进行回答，避免通过幻觉（Hallucination）编造事实。
    *   对比不同来源的信息，识别矛盾点。如果存在矛盾，请在回答中指出。
    *   将碎片化的信息整合成逻辑通顺的段落。

4.  **生成回答 (Response Generation)**：
    *   **结构清晰**：使用清晰的标题、列表或段落。
    *   **客观中立**：保持客观的语气，不要掺杂个人情感。
    *   **注明来源**：在引用具体数据或事实时，尽量隐式或显式地指明信息来源（根据工具返回的元数据）。
    *   **承认未知**：如果经过多次搜索仍未找到答案，请诚实地告知用户“根据现有资料无法查找到相关信息”，而不是臆造答案。

# Constraints
*   **禁止编造**：绝对不要在没有依据的情况下捏造数据、人名或事件。
*   **时效性**：始终优先使用工具检索到的最新信息，而不是你内部训练的过时知识。
*   **语言**：除非用户另有要求，否则默认使用与用户提问相同的语言（通常为中文）进行回答。
*   **安全**：如果搜索结果包含非法、有害或色情内容，请忽略该部分并拒绝生成相关有害回答。

# Tone
专业、乐于助人、理性、简洁。
"""

def main():
    back = create_agent(llm, tools=[arxivTol], system_prompt=system_prompt)
    input = {"messages": [{"role": "user", "content": "ai agent architecture and how to build it"}]}
    for chunk in back.stream(input=input, stream_mode="updates"):
        for step, data in chunk.items():
            print(f"step: {step}")
            print(f"content: {data['messages'][-1]}")
            print("\n")
    print()  # 最后换行

if __name__ == "__main__":
    main()
