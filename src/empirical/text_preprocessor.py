"""
Text preprocessing utilities.

This module cleans noisy Weibo text while preserving the core content used for
annotation and downstream empirical analysis.

Typical usage
-------------
    from src.empirical import preprocess_weibo_text
    clean_text = preprocess_weibo_text(raw_text)
"""

from __future__ import annotations

import re
from typing import Optional


def preprocess_weibo_text(
    text: str,
    max_length: int = 500,
    keep_hashtags: bool = True,
    dedupe_hashtags: bool = True,
) -> str:
    """
    Clean Weibo text by removing noise while preserving the substantive content.
    
    Parameters
    ----------
    text : str
        Raw Weibo text
    max_length : int
        Maximum retained length; longer text is truncated
    keep_hashtags : bool
        Whether to keep hashtag tokens
    dedupe_hashtags : bool
        Whether to deduplicate hashtag tokens
    
    Returns
    -------
    str
        Cleaned text
    """
    if not text or not isinstance(text, str):
        return ""
    
    original = text
    
    # 1. Remove URLs and link placeholders.
    # Common Weibo link patterns: O网页链接, O+title, or standard http(s) URLs.
    text = re.sub(r'O网页链接', '', text)
    text = re.sub(r'O[^\s#@]{2,50}', '', text)  # O+title placeholder
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'//\S+', '', text)  # Protocol-free URLs
    
    # 2. Remove video or media markers.
    # Patterns such as L用户微博视频 or L<user>的微博视频.
    text = re.sub(r'L\S+的微博视频', '', text)
    text = re.sub(r'L\S+微博视频', '', text)
    
    # 3. Strip repost prefixes while keeping the quoted content.
    # Matches forms such as //@username: or //@username：
    text = re.sub(r'//@[^:：]+[:：]\s*', '', text)
    
    # 4. Remove "original repost" markers and deletion notices.
    text = re.sub(r'转发原文[：:]\s*(抱歉，此微博已被作者删除。查看帮助[：:]?)?', '', text)
    text = re.sub(r'抱歉，作者已设置仅展示半年内微博，此微博已不可见。', '', text)
    text = re.sub(r'抱歉，此微博已被作者删除。', '', text)
    
    # 5. Remove location snippets.
    # Examples: 2北京 or 2绵阳·xxx
    text = re.sub(r'\s*2[^\s#@]{1,20}(·[^\s#@]{1,20})?', '', text)
    
    # 6. Remove @mentions while preserving sentence meaning.
    text = re.sub(r'@\S+', '', text)
    
    # 7. Process hashtags.
    if keep_hashtags:
        # Extract all hashtag tokens.
        hashtags = re.findall(r'#[^#]+#', text)
        
        if dedupe_hashtags:
            # Deduplicate while preserving order.
            seen = set()
            unique_hashtags = []
            for tag in hashtags:
                if tag not in seen:
                    seen.add(tag)
                    unique_hashtags.append(tag)
            hashtags = unique_hashtags
        
        # Remove all hashtags from the body text.
        text_without_tags = re.sub(r'#[^#]+#', '', text)
        
        # Limit the number of retained hashtags, prioritizing the most relevant ones.
        relevant_tags = [t for t in hashtags if '新冠' in t or '后遗症' in t or '疫情' in t]
        other_tags = [t for t in hashtags if t not in relevant_tags]
        
        # Keep relevant hashtags first, up to three total.
        final_tags = (relevant_tags + other_tags)[:3]
        
        # Recompose as hashtags first, body text second.
        text = ' '.join(final_tags) + ' ' + text_without_tags.strip()
    else:
        text = re.sub(r'#[^#]+#', '', text)
    
    # 8. Normalize whitespace.
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    # 9. Remove trailing expand markers.
    text = re.sub(r'\s*展开c?\s*$', '', text)
    
    # 10. Truncate long text, preserving the opening because it usually carries the core message.
    if len(text) > max_length:
        text = text[:max_length] + "..."
    
    # 11. If cleaning produces an empty string, fall back to the original text.
    if not text.strip():
        return original[:max_length] if len(original) > max_length else original
    
    return text


def extract_core_content(text: str) -> str:
    """
    Extract the core text for quick preview by removing hashtags, links, and mentions.
    """
    if not text:
        return ""
    
    # Remove hashtags.
    text = re.sub(r'#[^#]+#', '', text)
    # Remove links.
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'O\S+', '', text)
    # Remove @mentions.
    text = re.sub(r'@\S+', '', text)
    # Normalize whitespace.
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def is_valid_for_annotation(text: str, min_length: int = 5) -> bool:
    """
    Determine whether the text is suitable for annotation.

    Exclude texts that contain only hashtags, only deletion notices, or too
    little substantive content.
    """
    if not text:
        return False
    
    core = extract_core_content(text)
    
    # Too short.
    if len(core) < min_length:
        return False
    
    # Only deletion notices remain.
    if '已被作者删除' in text or '此微博已不可见' in text:
        if len(core) < 20:  # Very little content remains beyond the deletion notice
            return False
    
    return True


# Batch helper
def preprocess_batch(texts: list[str], **kwargs) -> list[str]:
    """Preprocess a batch of texts."""
    return [preprocess_weibo_text(t, **kwargs) for t in texts]











