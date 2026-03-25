"""
LLM-assisted annotator.

Use GPT-4- or Claude-class APIs to label Weibo posts for emotion and risk.

Annotation tasks
----------------
1. ``emotion_class``: high arousal (H), medium/neutral (M), low arousal (L)
2. ``risk_class``: risk information (risk) vs. no-risk information (norisk)

Typical usage
-------------
    annotator = LLMAnnotator(provider="openai", api_key="...")
    result = annotator.annotate(text)
    # result: {"emotion": "H", "risk": "risk", "confidence": 0.9, "reasoning": "..."}
"""

from __future__ import annotations

import json
import time
import logging
from typing import Literal, Optional, Dict, Any, List
from dataclasses import dataclass, asdict
from pathlib import Path

# ================== Automatic network configuration ==================
# In proxy-restricted environments, clear conflicting variables and use a local tunnel
import os

# Clear no_proxy so direct connections do not silently fail
os.environ.pop("no_proxy", None)
os.environ.pop("NO_PROXY", None)

# Configure a local SOCKS5 proxy; adjust host/port if needed
PROXY_URL = "socks5://127.0.0.1:1080"
os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
os.environ["ALL_PROXY"] = PROXY_URL
# ================== End automatic network configuration ==================

logger = logging.getLogger(__name__)


@dataclass
class AnnotationResult:
    """Result for a single annotated post."""
    text: str
    emotion_class: Literal["H", "M", "L"]  # High / medium / low arousal
    risk_class: Literal["risk", "norisk"]  # Risk / no-risk
    emotion_confidence: float  # Emotion-confidence score in [0, 1]
    risk_confidence: float  # Risk-confidence score in [0, 1]
    reasoning: str  # Short model rationale
    raw_response: str  # Raw response for debugging
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================
# Prompt-template design
# ============================================================

SYSTEM_PROMPT = """你是一位社交媒体内容分析专家，专门研究公共卫生事件中的公众情绪和风险感知。
你的任务是对微博帖子进行两个维度的分类：情绪唤醒度和风险信息类型。直接输出单个 JSON 对象，禁止输出思考过程/思维链/markdown 代码块/其他文本/多余符号。

## 情绪唤醒度分类 (emotion_class)

将帖子分为三类：

**H (高唤醒 High-Arousal)**：表达强烈情绪
- 愤怒、激动、攻击性言论
- 恐惧、恐慌
- 讽刺、嘲讽、阴阳怪气
- 使用脏话、攻击性词汇
- 情绪化的质疑或指责
- 参考词汇：傻子、人血馒头、小丑、反智、造谣、呵呵、离谱、水深火热、制造焦虑、毁了

**M (中性 Medium/Neutral)**：理性、平和的表达
- 客观陈述事实、新闻报道
- 理性讨论、提问
- 表达支持、鼓励、感谢
- 科普、解释性内容
- 中立的转发或评论

**L (低唤醒 Low-Arousal)**：消极但不激烈的情绪
- 焦虑、担忧、不安
- 困惑、迷茫
- 无奈、无力感
- 悲伤、失落
- 怀疑但非攻击性的质疑
- 参考词汇：太难了、失眠、无语、emo、煎熬、怎么办、难受、不知道、受够了、撑不住

## 风险信息分类 (risk_class)

**核心判断原则**：帖子内容是否会让读者感知到"新冠/后遗症对身体有负面影响"？

**risk (风险信息)**：传递"新冠有风险"的信号
- 描述任何身体功能变化或异常（即使语气轻松或调侃）：
  - 神经系统：失眠、脑雾、头痛、记忆力下降、嗅觉/味觉丧失
  - 心血管：心悸、心率不齐、胸闷、气短
  - 运动系统：乏力、肌肉酸痛、关节疼痛、腿软
  - 消化系统：胃胀、腹泻、食欲下降
  - 生殖系统：性欲下降、性功能障碍、月经异常
  - 皮肤：红疹、过敏
  - 其他：低烧、虚汗、易感染
- 强调后遗症的严重性、不可逆性、长期性
- 报道后遗症案例、研究数据
- 传播恐惧或警示信息
- 质疑官方"无后遗症"说法

**norisk (无风险信息)**：传递"新冠可控/不严重"的信号
- **主动**强调后遗症可康复、不严重、可控
- 官方安抚性发言、专家科普（内容为正面）
- 批评"贩卖焦虑"、"制造恐慌"
- 治疗成功案例（强调康复）
- 与新冠后遗症**完全无关**的内容
- 参考表述：可以恢复、没有证据表明、不会有后遗症、心理作用

**关键边界案例**：
- "性欲没有了" → **risk**（生殖功能变化=风险信号，不管语气）
- "阳过后膝盖疼" → **risk**（症状描述=风险信号）
- "后遗症可以慢慢恢复" → **norisk**（主动安抚）
- 仅有话题标签无实质内容 → **norisk**（无法判断）
- 中性提问如"有人有后遗症吗" → **risk**（引发风险讨论）
- 中医养生理论（无症状描述）→ **norisk**（科普无风险信号）
- 治疗后"血细胞恢复正常" → **norisk**（康复=安抚）

## 输出格式

请严格按照以下 JSON 格式输出（无其他内容）：
{"emotion_class": "H"|"M"|"L", "emotion_confidence": 0.0-1.0, "risk_class": "risk"|"norisk", "risk_confidence": 0.0-1.0, "reasoning": "简要分类理由"}

## 注意事项
1. 参考词汇仅供参考，需结合上下文判断（如讽刺引用"张文宏"仍可能是H+risk）
2. 帖子太短或仅有话题标签无实质内容时，默认 M + norisk，置信度 0.5
3. 置信度：1.0=非常确定，0.5=不确定
4. **语气轻松不代表无风险**：调侃式描述症状仍是 risk
"""

USER_PROMPT_TEMPLATE = """请分析以下微博帖子：

---
{text}
---

请按照要求输出 JSON 格式的分类结果。"""


class LLMAnnotator:
    """
    LLM-assisted annotator.

    Supports both OpenAI-style and Anthropic APIs.

    Parameters
    ----------
    provider : str
        API provider, either ``openai`` or ``anthropic``.
    api_key : str
        API key.
    model : str, optional
        Model name; selected automatically from ``provider`` by default.
    max_retries : int
        Maximum number of retries.
    retry_delay : float
        Retry delay in seconds.
    """
    
    def __init__(
        self,
        provider: Literal["openai", "anthropic"] = "openai",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        base_url: Optional[str] = None,  # Supports self-hosted or OpenAI-compatible endpoints (e.g. local Qwen)
    ):
        self.provider = provider
        self.api_key = api_key
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.base_url = base_url
        
        # Default model selection
        if model is None:
            self.model = "gpt-4o-mini" if provider == "openai" else "claude-3-haiku-20240307"
        else:
            self.model = model
        
        # Initialize the API client
        self._client = None
        self._init_client()
        
        # Running usage statistics
        self.total_tokens = 0
        self.total_requests = 0
    
    def _init_client(self):
        """Initialize the API client."""
        if self.provider == "openai":
            try:
                from openai import OpenAI
                if self.base_url:
                    self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
                else:
                    self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("Please install openai first: pip install openai")
        elif self.provider == "anthropic":
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("Please install anthropic first: pip install anthropic")
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def _call_openai(self, text: str, max_tokens: int = 512) -> tuple[str, int]:
        """Call the OpenAI-compatible API."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,  # Lower temperature for more stable outputs
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        tokens = response.usage.total_tokens if response.usage else 0
        return content, tokens
    
    def _call_anthropic(self, text: str) -> tuple[str, int]:
        """Call the Anthropic API."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=256,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)},
            ],
        )
        content = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens
        return content, tokens
    
    def _parse_response(self, response: str, text: str) -> AnnotationResult:
        """Parse an LLM response into a structured annotation."""
        try:
            json_str = self._extract_json(response)
            data = json.loads(json_str)
            
            return AnnotationResult(
                text=text,
                emotion_class=data.get("emotion_class", "M"),
                risk_class=data.get("risk_class", "norisk"),
                emotion_confidence=float(data.get("emotion_confidence", 0.5)),
                risk_confidence=float(data.get("risk_confidence", 0.5)),
                reasoning=data.get("reasoning", ""),
                raw_response=response,
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning(f"Failed to parse response: {e}, response={response[:100]}")
            # Fall back to a safe default result
            return AnnotationResult(
                text=text,
                emotion_class="M",
                risk_class="norisk",
                emotion_confidence=0.0,
                risk_confidence=0.0,
                reasoning=f"Parse failed: {e}",
                raw_response=response,
            )

    @staticmethod
    def _extract_json(resp: str) -> str:
        """
        Extract a JSON object from the raw response and strip ``<think>`` tags,
        markdown fences, and other wrappers when present.
        """
        import re
        # Remove <think>...</think> blocks
        resp = re.sub(r"<think>.*?</think>", "", resp, flags=re.S)
        # Prefer fenced ```json ... ``` blocks when available
        m = re.search(r"```json(.*?)```", resp, flags=re.S | re.I)
        if m:
            return m.group(1).strip()
        # Otherwise take the first {...} block
        m = re.search(r"\{.*\}", resp, flags=re.S)
        if m:
            return m.group(0)
        # If nothing matches, return the raw text and let JSON parsing fail
        return resp.strip()
    
    def annotate(self, text: str, max_tokens: int = 512) -> AnnotationResult:
        """
        Annotate a single text.

        Parameters
        ----------
        text : str
            Text to annotate.
        max_tokens : int
            Maximum output tokens so reasoning traces do not exhaust the budget.

        Returns
        -------
        AnnotationResult
            Annotation result.
        """
        # Preprocess by truncating very long inputs
        text = text[:500] if len(text) > 500 else text
        
        # Skip very short texts
        if len(text.strip()) < 5:
            return AnnotationResult(
                text=text,
                emotion_class="M",
                risk_class="norisk",
                emotion_confidence=0.0,
                risk_confidence=0.0,
                reasoning="Text too short",
                raw_response="",
            )
        
        # Retry loop
        for attempt in range(self.max_retries):
            try:
                if self.provider == "openai":
                    response, tokens = self._call_openai(text, max_tokens=max_tokens)
                else:
                    response, tokens = self._call_anthropic(text)
                
                self.total_tokens += tokens
                self.total_requests += 1
                
                return self._parse_response(response, text)
                
            except Exception as e:
                logger.warning(f"API call failed (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
        
        # All retries failed
        return AnnotationResult(
            text=text,
            emotion_class="M",
            risk_class="norisk",
            emotion_confidence=0.0,
            risk_confidence=0.0,
            reasoning="API call failed",
            raw_response="",
        )
    
    def annotate_batch(
        self,
        texts: List[str],
        output_path: Optional[Path] = None,
        progress_fn=None,
    ) -> List[AnnotationResult]:
        """
        Annotate a batch of texts.

        Parameters
        ----------
        texts : List[str]
            List of texts to annotate.
        output_path : Path, optional
            Output path; each result is appended to support resuming.
        progress_fn : callable, optional
            Progress callback with signature ``progress_fn(current, total)``.

        Returns
        -------
        List[AnnotationResult]
            List of annotation results.
        """
        results = []
        
        # If an output file exists, resume from the already processed count
        start_idx = 0
        if output_path and output_path.exists():
            with open(output_path, "r", encoding="utf-8") as f:
                start_idx = sum(1 for _ in f)
            logger.info(f"Resume enabled: starting from record {start_idx}")
        
        # Open the output file in append mode
        out_file = None
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            out_file = open(output_path, "a", encoding="utf-8")
        
        try:
            for i, text in enumerate(texts):
                if i < start_idx:
                    continue  # Skip items that have already been processed
                
                result = self.annotate(text)
                results.append(result)
                
                # Persist the result
                if out_file:
                    out_file.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
                    out_file.flush()
                
                # Trigger progress callback
                if progress_fn:
                    progress_fn(i + 1, len(texts))
                
                # Mild pacing to reduce rate-limit pressure
                time.sleep(0.1)
                
        finally:
            if out_file:
                out_file.close()
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Return usage statistics."""
        return {
            "provider": self.provider,
            "model": self.model,
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self._estimate_cost(),
        }
    
    def _estimate_cost(self) -> float:
        """Estimate API cost in USD."""
        # Rough estimate only; consult official pricing for exact costs
        if self.provider == "openai":
            if "gpt-4o-mini" in self.model:
                return self.total_tokens * 0.00015 / 1000  # $0.15/1M input
            elif "gpt-4o" in self.model:
                return self.total_tokens * 0.005 / 1000  # $5/1M input
        elif self.provider == "anthropic":
            if "haiku" in self.model:
                return self.total_tokens * 0.00025 / 1000  # $0.25/1M input
            elif "sonnet" in self.model:
                return self.total_tokens * 0.003 / 1000  # $3/1M input
        return 0.0


# ============================================================
# Convenience helper
# ============================================================

def annotate_sample(
    texts: List[str],
    provider: str = "openai",
    api_key: Optional[str] = None,
    output_path: Optional[str] = None,
    sample_size: int = 100,
) -> List[AnnotationResult]:
    """
    Convenience helper for annotating a sampled subset.

    Parameters
    ----------
    texts : List[str]
        Full text pool.
    provider : str
        API provider.
    api_key : str
        API key; if ``None``, read from environment variables.
    output_path : str
        Output path.
    sample_size : int
        Number of sampled texts.

    Returns
    -------
    List[AnnotationResult]
        Annotation results.
    """
    import random
    import os
    
    # Resolve the API key
    if api_key is None:
        if provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
        else:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
    
    if not api_key:
        raise ValueError(f"Please set the API key: {provider.upper()}_API_KEY")
    
    # Draw the sample
    if len(texts) > sample_size:
        texts = random.sample(texts, sample_size)
    
    # Run annotation
    annotator = LLMAnnotator(provider=provider, api_key=api_key)
    
    def progress(cur, total):
        if cur % 10 == 0:
            print(f"Progress: {cur}/{total}")
    
    results = annotator.annotate_batch(
        texts,
        output_path=Path(output_path) if output_path else None,
        progress_fn=progress,
    )
    
    # Print summary statistics
    stats = annotator.get_stats()
    print(f"\n=== Annotation complete ===")
    print(f"Total requests: {stats['total_requests']}")
    print(f"Total tokens: {stats['total_tokens']}")
    print(f"Estimated cost: ${stats['estimated_cost_usd']:.4f}")
    
    return results
