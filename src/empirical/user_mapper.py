"""
User-type mapper

Map Weibo verification labels to the model categories:
- mainstream: mainstream media accounts (blue-V media)
- wemedia: influential self-media / opinion leaders (yellow-V)
- public: ordinary public users (red-V or unverified)
- other: other blue-V accounts that are not media

Typical usage:
    mapper = UserTypeMapper()
    user_type = mapper.map_verify_type(verify_typ, user_name)
"""

from __future__ import annotations

import re
from typing import Literal, Optional, Set
from dataclasses import dataclass
from pathlib import Path


# Mainstream-media keywords used to identify media accounts among blue-V users.
MAINSTREAM_KEYWORDS = {
    # Central-level media
    "人民日报", "新华社", "央视", "CCTV", "中国日报", "光明日报", "经济日报",
    "中央广播", "环球时报", "参考消息", "中国新闻网", "中国青年报",
    # Local media
    "新京报", "澎湃新闻", "南方都市报", "南方周末", "北京青年报", "北京晚报",
    "上海观察", "解放日报", "文汇报", "新民晚报", "广州日报", "羊城晚报",
    "钱江晚报", "都市快报", "楚天都市报", "华西都市报", "成都商报",
    "大河报", "齐鲁晚报", "半岛都市报", "辽沈晚报", "新文化报",
    # Specialized media
    "财新", "第一财经", "21世纪经济报道", "经济观察报", "证券时报",
    "健康报", "医学界", "丁香园", "健康时报",
    # Generic suffixes
    "日报", "晚报", "时报", "周刊", "新闻", "电视台", "广播",
}

# Government or official-institution keywords
GOVERNMENT_KEYWORDS = {
    "发布", "政府", "公安", "卫健委", "疾控中心", "CDC", "卫生健康",
    "市场监管", "应急管理", "外交部", "国务院", "人大", "政协",
}


def _load_official_list() -> Set[str]:
    """
    Load the official-media allowlist and return exact-match mainstream-media names.

    The loader first checks `data/config/official_media_list.txt` and falls back to `dataset/官媒清单.txt` when needed.
    Supported line formats:
    - name
    - uid,name  (uid is ignored; only the name is used)
    Missing files simply yield an empty set.
    """
    names: Set[str] = set()
    try:
        base = Path(__file__).resolve().parents[2]  # project root
        path = base / "data/config/official_media_list.txt"
        if not path.exists():
            path = base / "dataset/官媒清单.txt"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if "," in s:
                    _, name = s.split(",", 1)
                    name = name.strip()
                else:
                    name = s
                if name and not name.isdigit():
                    names.add(name)
    except Exception:
        # Fail quietly so path or encoding issues do not break the pipeline.
        return set()
    return names


@dataclass
class UserTypeResult:
    """Result of user-type mapping."""
    user_type: Literal["mainstream", "wemedia", "public", "government", "other"]
    confidence: float  # Confidence score
    reason: str  # Mapping rationale


class UserTypeMapper:
    """
    User-type mapper.

    Infer the user role from Weibo verification labels and account names.

    Parameters
    ----------
    custom_mainstream : Set[str], optional
        Custom mainstream-media allowlist (exact match).
    custom_wemedia : Set[str], optional
        Custom we-media / influencer allowlist (exact match).
    """
    
    def __init__(
        self,
        custom_mainstream: Optional[Set[str]] = None,
        custom_wemedia: Optional[Set[str]] = None,
    ):
        official_list = _load_official_list()
        self.custom_mainstream = (custom_mainstream or set()) | official_list
        self.custom_wemedia = custom_wemedia or set()
        
        # Compile keyword regexes.
        self.mainstream_pattern = re.compile(
            "|".join(re.escape(kw) for kw in MAINSTREAM_KEYWORDS),
            re.IGNORECASE
        )
        self.government_pattern = re.compile(
            "|".join(re.escape(kw) for kw in GOVERNMENT_KEYWORDS),
            re.IGNORECASE
        )
    
    def map_verify_type(
        self,
        verify_typ: str,
        user_name: str = "",
    ) -> UserTypeResult:
        """
        Map a user to a model role.
        
        Parameters
        ----------
        verify_typ : str
            Weibo verification type, such as blue-V, yellow-V, red-V, or unverified
        user_name : str
            User name, used to further distinguish blue-V account types
            
        Returns
        -------
        UserTypeResult
            Mapped user type with confidence
        """
        verify_typ = str(verify_typ).strip() if verify_typ else ""
        user_name = str(user_name).strip() if user_name else ""
        
        # 1. Custom allowlists take priority.
        if user_name in self.custom_mainstream:
            return UserTypeResult("mainstream", 1.0, "custom mainstream-media allowlist")
        if user_name in self.custom_wemedia:
            return UserTypeResult("wemedia", 1.0, "custom we-media allowlist")
        
        # 2. Infer the type from verification labels.
        if "蓝V" in verify_typ or "蓝v" in verify_typ.lower():
            # Blue-V accounts require additional keyword checks.
            if self.mainstream_pattern.search(user_name):
                return UserTypeResult("mainstream", 0.9, f"blue-V account matched media keywords")
            elif self.government_pattern.search(user_name):
                return UserTypeResult("government", 0.9, f"blue-V account matched government keywords")
            else:
                return UserTypeResult("other", 0.7, "blue-V account not identified as media or government")
        
        elif "黄V" in verify_typ or "黄v" in verify_typ.lower():
            return UserTypeResult("wemedia", 0.95, "yellow-V account (high-influence individual)")
        
        elif "红V" in verify_typ or "红v" in verify_typ.lower():
            return UserTypeResult("public", 0.9, "red-V account (ordinary individual)")
        
        else:
            # Unverified or other labels fall back to public.
            return UserTypeResult("public", 0.85, "unverified user")
    
    def is_media_source(self, user_type: str) -> bool:
        """Return whether the user acts as a media source."""
        return user_type in ("mainstream", "wemedia", "government")
    
    def is_public(self, user_type: str) -> bool:
        """Return whether the user belongs to the public group."""
        return user_type in ("public",)


def map_user_types_batch(
    verify_types: list,
    user_names: list,
    mapper: Optional[UserTypeMapper] = None,
) -> list:
    """
    Map many users to model roles in batch.

    Parameters
    ----------
    verify_types : list
        Verification-type list.
    user_names : list
        User-name list.
    mapper : UserTypeMapper, optional
        Mapper instance.

    Returns
    -------
    list
        List of mapped user types.
    """
    if mapper is None:
        mapper = UserTypeMapper()
    
    results = []
    for vt, un in zip(verify_types, user_names):
        result = mapper.map_verify_type(vt, un)
        results.append(result.user_type)
    
    return results

