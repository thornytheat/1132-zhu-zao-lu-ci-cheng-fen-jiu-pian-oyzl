"""按同牌号历史支持核定每炉回炉料配比。

现场想提高回炉料配比以降本，但配比越高越偏离历史样本分布，炉前到终检的稳健
残差估算会随之外移：偏低元素更容易补料救回，偏高元素更容易冲出上限。裁决只在
同牌号历史真正出现过的配比上取值，候选不超出历史支持上限、也不超过上游可供量，
选择最高的、所有应验元素都能救回的取值；找不到可救回的取值就整炉挂起，不保留
任何台架预留。
"""
from dataclasses import dataclass
from math import isfinite

ADJUSTED = "配比核定"
HELD = "整炉挂起"
MATERIAL_BLOCKED = "料批凭证待查"


@dataclass(frozen=True, slots=True)
class BlendCandidate:
    ratio: float
    feasible: bool
    elements: tuple

    def evidence(self) -> dict:
        return {"配比": round(self.ratio, 5), "可行": self.feasible,
                "元素": [dict(item) for item in self.elements]}


@dataclass(frozen=True, slots=True)
class BlendVerdict:
    heat: str
    grade: str
    upstream: float | None
    support: tuple
    ratio: float | None
    state: str
    reason: str | None
    blocking_element: str | None
    candidates: tuple
    frozen: bool = False

    def evidence(self) -> dict:
        return {
            "炉次": self.heat,
            "牌号": self.grade,
            "上游配比": round(self.upstream, 5) if self.upstream is not None else None,
            "历史支持": [round(item, 5) for item in self.support],
            "核定回炉料配比": round(self.ratio, 5) if self.ratio is not None else None,
            "配比裁决": self.state,
            "阻塞元素": self.blocking_element,
            "阻塞原因": self.reason,
            "已交割保持": self.frozen,
            "候选配比": [item.evidence() for item in self.candidates],
        }


def validated_ratio(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError("UPSTREAM_RATIO_INVALID")
    if value < 0 or value > 1:
        raise ValueError("UPSTREAM_RATIO_RANGE")
    return float(value)


def ratio_support(archive, day, *, grade) -> tuple:
    """同牌号在决策日可见的归档配比，按归档号去重并冻结冲突版本。"""
    indexed = {}
    conflicting = set()
    for item in archive:
        if not (item.closed and item.heated < day and item.published < day and item.grade == grade):
            continue
        if item.archive in indexed and indexed[item.archive] != item:
            conflicting.add(item.archive)
        indexed[item.archive] = item
    return tuple(sorted({row.reclaim for key, row in indexed.items() if key not in conflicting}))


def blend_candidates(support, upstream=None) -> tuple:
    """生成候选配比：同牌号历史已见取值，加上被夹进支持区间的上游取值。

    配比不得超出同牌号历史支持，所以候选必须落在历史已见配比的区间
    ``[min, max]`` 内；同时用量不能超过上游可供量，因此再与上游配比取较小者。
    上游配比高于历史支持上限时压到上限；低于下限时，既够不到支持区间又不能
    超出上游供应，没有可核定取值。
    """
    values = tuple(sorted({float(item) for item in support}))
    if not values:
        return ()
    low, high = values[0], values[-1]
    if upstream is None:
        limit = high
    else:
        limit = validated_ratio(upstream)
        if limit < low:
            return ()
        limit = min(limit, high)
    planned = {value for value in values if value <= limit}
    planned.add(limit)
    return tuple(sorted(planned))


def adjudicate_blend(*, heat, grade, upstream, support, assess, frozen=False):
    """为单炉裁决配比。

    ``assess(ratio)`` 返回该配比下每个应验元素的评估，元素字典至少包含
    ``element``、``state``、``feasible``。只有全部应验元素可行，该配比才算可救回。
    """
    support = tuple(sorted({float(item) for item in support}))
    upstream = None if upstream is None else validated_ratio(upstream)
    candidates = blend_candidates(support, upstream)
    if not candidates:
        reason = "同牌号历史支持不足" if not support else "上游配比超出同牌号历史支持"
        return BlendVerdict(heat, grade, upstream, support, None, HELD, reason, None, (), frozen)
    assessed = []
    for ratio in candidates:
        elements = tuple(dict(item) for item in assess(ratio))
        feasible = bool(elements) and all(item["feasible"] for item in elements)
        assessed.append(BlendCandidate(ratio, feasible, elements))
    feasible = [item for item in assessed if item.feasible]
    if feasible:
        chosen = max(feasible, key=lambda item: item.ratio)
        return BlendVerdict(heat, grade, upstream, support, chosen.ratio, ADJUSTED, None, None, tuple(assessed), frozen)
    element, reason = _blocking(assessed[-1])
    return BlendVerdict(heat, grade, upstream, support, None, HELD, reason, element, tuple(assessed), frozen)


def _blocking(candidate: BlendCandidate) -> tuple:
    for item in candidate.elements:
        if not item["feasible"]:
            return item["element"], item["state"]
    return None, "无可救回配比"
