"""回炉料配比裁决：历史支持、可救回配比、整炉挂起与上游重算。"""
import pytest

from foundrychem.charge_correction.blend import (
    ADJUSTED,
    HELD,
    BlendVerdict,
    adjudicate_blend,
    blend_candidates,
    ratio_support,
    validated_ratio,
)
from foundrychem.chemistry_residuals.contracts import HeatHistory
from foundrychem.pipeline import run


def history(**fields):
    data = dict(archive="A", grade="G", element="E", heated=1, published=1, closed=1,
                reclaim=0.3, mass=100.0, temp=1400.0, before=1.0, after=1.0)
    data.update(fields)
    return HeatHistory.parse(data)


@pytest.fixture
def archive():
    return [history(archive="A1", reclaim=0.2), history(archive="A2", reclaim=0.35),
            history(archive="A3", reclaim=0.5), history(archive="A4", reclaim=0.8, published=99)]


def assess_by(states):
    """把 (配比 -> 每元素状态) 映射转换为裁决回调。"""
    def assess(ratio):
        return [dict(element=element, state=state, feasible=state == "合格区间")
                for element, state in states[ratio].items()]
    return assess


def test_support_only_counts_visible_closed_history(archive):
    # 归档尚未发布的高配比不能进入支持，避免把估算外推到未见样本
    assert ratio_support(archive, 10, grade="G") == (0.2, 0.35, 0.5)


def test_support_conflicting_archive_version_is_frozen(archive):
    conflicting = [history(archive="A2", reclaim=0.35), history(archive="A2", reclaim=0.9)]
    assert ratio_support(conflicting, 10, grade="G") == ()


def test_candidates_never_exceed_history_support_or_upstream():
    support = (0.2, 0.35, 0.5)
    assert blend_candidates(support, 0.4) == (0.2, 0.35, 0.4)
    assert blend_candidates(support, 0.9) == (0.2, 0.35, 0.5)
    assert blend_candidates(support, None) == support


def test_upstream_below_support_has_no_admissible_target():
    # 低到历史区间之外且低于上游可供量的配比没有可核定取值
    assert blend_candidates((0.2, 0.35, 0.5), 0.1) == ()


def test_ratio_outside_unit_interval_is_rejected():
    for value in (-0.01, 1.01, True, float("nan")):
        with pytest.raises(ValueError):
            validated_ratio(value)


def test_highest_feasible_ratio_is_chosen_to_reuse_more_reclaim():
    states = {0.2: {"Si": "合格区间"}, 0.35: {"Si": "合格区间"}, 0.5: {"Si": "成分下界偏低"}}
    verdict = adjudicate_blend(heat="H", grade="G", upstream=0.5, support=(0.2, 0.35, 0.5),
                               assess=assess_by(states))
    assert verdict.state == ADJUSTED
    assert verdict.ratio == 0.35


def test_any_unrecoverable_element_holds_whole_heat_without_ratio():
    states = {0.2: {"Si": "合格区间", "Mn": "成分上界超差"},
              0.35: {"Si": "合格区间", "Mn": "成分上界超差"}}
    verdict = adjudicate_blend(heat="H", grade="G", upstream=0.35, support=(0.2, 0.35),
                               assess=assess_by(states))
    assert verdict.state == HELD
    assert verdict.ratio is None
    assert verdict.blocking_element == "Mn"
    assert verdict.reason == "成分上界超差"


def test_held_verdict_keeps_every_candidate_for_audit():
    states = {0.2: {"Si": "成分下界偏低"}}
    verdict = adjudicate_blend(heat="H", grade="G", upstream=0.2, support=(0.2,), assess=assess_by(states))
    assert verdict.ratio is None
    assert [item.ratio for item in verdict.candidates] == [0.2]
    assert verdict.evidence()["候选配比"][0]["可行"] is False


def test_missing_support_holds_heat_with_explicit_reason():
    verdict = adjudicate_blend(heat="H", grade="G", upstream=0.3, support=(), assess=assess_by({}))
    assert isinstance(verdict, BlendVerdict)
    assert verdict.state == HELD
    assert verdict.reason == "同牌号历史支持不足"
    assert verdict.ratio is None


def test_upstream_above_support_is_clamped_to_history_maximum():
    states = {0.2: {"Si": "合格区间"}, 0.35: {"Si": "合格区间"}, 0.5: {"Si": "合格区间"}}
    verdict = adjudicate_blend(heat="H", grade="G", upstream=0.9, support=(0.2, 0.35, 0.5),
                               assess=assess_by(states))
    assert verdict.ratio == 0.5


def test_upstream_update_recomputes_estimates_reservation_and_release():
    baseline = run(45)
    target = next(b for b in baseline["blend"] if b["炉次"] == "HJ-02" and b["核定回炉料配比"] is not None)
    assert target["核定回炉料配比"] == pytest.approx(0.351)

    revised = run(45, upstream={"HJ-02": 0.542})
    changed = next(b for b in revised["blend"] if b["炉次"] == "HJ-02")
    assert changed["核定回炉料配比"] == pytest.approx(0.542)
    base_rows = {(row["heat"], row["element"]): row for row in baseline["rows"]}
    moved = {(row["heat"], row["element"]): row for row in revised["rows"]}
    assert any(moved[key]["predicted"] != base_rows[key]["predicted"]
               for key in base_rows if key[0] == "HJ-02")
    assert revised["metrics"]["复验预留单位"] != baseline["metrics"]["复验预留单位"]


def test_delivered_heats_keep_original_record_after_upstream_update():
    baseline = run(45)
    delivered = set(baseline["delivered"])
    assert delivered
    revised = run(45, upstream={heat: 0.9 for heat in delivered})
    before = {row["heat"]: row for row in baseline["rows"]}
    after = {row["heat"]: row for row in revised["rows"]}
    for heat in delivered:
        assert after[heat] == before[heat]
        evidence = next(b for b in revised["blend"] if b["炉次"] == heat)
        assert evidence["已交割保持"] is True


def test_repeating_same_upstream_update_is_stable():
    update = {"HJ-02": 0.542, "HJ-05": 0.381}
    first = run(45, upstream=update)
    second = run(45, upstream=update)
    assert first == second
    assert first["audit_id"] == second["audit_id"]


def test_upstream_ratio_outside_support_holds_heat_without_reservation():
    revised = run(45, upstream={"HJ-02": 0.05})
    evidence = next(b for b in revised["blend"] if b["炉次"] == "HJ-02")
    assert evidence["配比裁决"] == HELD
    assert evidence["阻塞原因"] == "上游配比超出同牌号历史支持"
    assert all(row["approved_units"] == 0 for row in revised["rows"] if row["heat"] == "HJ-02")


def test_upstream_update_leaves_unrelated_heats_untouched():
    baseline = run(45)
    revised = run(45, upstream={"HJ-02": 0.542})
    untouched = {row["heat"] for row in baseline["rows"] if row["heat"] != "HJ-02"}
    before = {(row["heat"], row["element"]): row for row in baseline["rows"]}
    after = {(row["heat"], row["element"]): row for row in revised["rows"]}
    for key in before:
        if key[0] in untouched:
            assert after[key] == before[key]
