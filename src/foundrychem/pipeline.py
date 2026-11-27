from hashlib import sha256
from pathlib import Path
from json import loads

from .ladle_assays import service as assays
from .material_grade import service as materials
from .chemistry_residuals import service as prediction
from .alloy_tolerance import service as limits
from .charge_correction import service as dosing
from .charge_correction import blend as blending
from .heat_release import service as finishing

ROOT=Path(__file__).resolve().parents[2]
SOURCES=("front_laboratory.ndjson","charge_material_trace.ndjson","archived_final_assays.ndjson","release_tickets.ndjson","independent_certificates.ndjson")


def read_assay_file(stem):
    data=(ROOT/"sample_data"/stem).read_bytes()
    rows=[]
    for entry in data.splitlines():
        try:
            rows.append(loads(entry))
        except ValueError:
            rows.append(None)
    return rows,sha256(data).hexdigest()


def workstep(title,summary,records):
    return {"title":title,"summary":summary,"records":records}


def calibrations(archive, settings):
    estimates={}
    for grade, elements in settings["grade_bounds"].items():
        for element in elements:
            archive_rows=prediction.eligible(archive,settings["day"],grade=grade,element=element)
            retained=prediction.eligible(archive,settings["holdout_mark"],grade=grade,element=element)
            validated=[row for row in archive_rows if row.published >= settings["holdout_mark"]]
            baselines=prediction.calibrate(retained,penalty=settings["ridge"])
            replay=[]
            for entry in validated:
                expected,_=prediction.residual(baselines,prediction.features(entry.reclaim,entry.mass,entry.temp))
                replay.append((entry.after,entry.before+expected))
            estimates[(grade,element)]=(baselines,limits.empirical_errors(replay))
    return estimates


def element_assessment(*, fit, evidence, sample, grade, element, ratio, mass_kg, melt_temp, bounds, scale, settings):
    """按给定回炉料配比估算单个应验元素，并判断能否在安全余量内救回。

    低成分（下界偏低）可用补料抬升，但所需步进不得超过已验证安全空间及元素
    额度；高成分、工况外和量具异常的读数不能用配比救回。``feasible`` 为真
    表示该元素在此配比下无需纠偏或可完整补料。
    """
    drift,distance=prediction.residual(fit,prediction.features(ratio,mass_kg,melt_temp))
    value=max(0.0,sample["pre_pct"]+drift)
    lower,upper=bounds
    element_spec=limits.ElementLimit.parse(dict(element=element,grade=grade,low=lower,high=upper,predicted=value,
                                 shift=sample["spread"]/2,distance=distance,minimum_validation=settings["required_support"]))
    decision=limits.check_band(element_spec,evidence,support_distance=settings["distance_limit"])
    required_units=safe_units=0
    rules=scale.get(element)
    if rules:
        template=dosing.CorrectionBatch.parse(dict(heat="估算",element=element,grade=grade,state=decision["state"],
                    deficit=decision["deficit"],space=decision["space"],mass_kg=mass_kg,priority=decision["risk"]))
        required_units,safe_units=dosing.bench_units(template,rules["gain"],rules["step"])
    if decision["state"]=="合格区间":
        feasible=True
    elif decision["state"]=="成分下界偏低" and rules:
        feasible=required_units<=safe_units and required_units<=rules["limit"]
    else:
        feasible=False
    return dict(element=element,state=decision["state"],feasible=feasible,deficit=decision["deficit"],
                space=decision["space"],risk=decision["risk"],predicted=value,low=decision["low"],high=decision["high"],
                distance=distance,drift=drift,pre_pct=sample["pre_pct"],spread=sample["spread"],
                required_units=required_units,safe_units=safe_units)


def prepare(config, batches):
    """解析五份输入并完成与配比无关的建模，返回后续裁决复用的上下文。"""
    input_assays, input_material, archive, input_release=[service.inspect(data[0]) for service,data in zip((assays,materials,prediction,finishing),batches[:4],strict=True)]
    measurements,bad_lab=assays.review_assays(input_assays.records,config["day"],config["assay_spread"])
    lab_reviews=assays.examine_lab_groups(input_assays.records,day=config["day"],
                                          repeat_limit=config["repeat_limit"],interlab_limit=config["assay_spread"])
    lab_stops=assays.risky_pairs(lab_reviews)
    material_index,bad_material=materials.material_balance(input_material.records,config["day"])
    unique_tickets={record.trace:record for record in input_material.records}
    approved_certificates,certificate_alerts,certificate_errors=materials.verify_materials(unique_tickets.values(),batches[4][0],day=config["day"])
    cert_totals=materials.mass_by_certificate(approved_certificates,certificate_alerts)
    missing_certificates={record["炉次"] for record in certificate_alerts}
    by_heat={row["heat"]:dict(row,blocked=row["blocked"] or row["heat"] in missing_certificates) for row in material_index}
    samples_by_heat={}
    for sample in measurements:
        samples_by_heat.setdefault(sample["heat"],{})[sample["element"]]=sample
    visible_pairs={}
    for line in input_assays.records:
        if line.day<=config["day"] and line.arrived<=config["day"]:
            visible_pairs.setdefault(line.heat,set()).add(line.element)
    return dict(config=config,batches=batches,input_assays=input_assays,input_material=input_material,
                archive=archive,input_release=input_release,measurements=measurements,bad_lab=bad_lab,
                lab_reviews=lab_reviews,lab_stops=lab_stops,material_index=material_index,bad_material=bad_material,
                approved_certificates=approved_certificates,certificate_alerts=certificate_alerts,
                certificate_errors=certificate_errors,cert_totals=cert_totals,by_heat=by_heat,
                samples_by_heat=samples_by_heat,visible_pairs=visible_pairs,
                estimates=calibrations(archive.records,config),
                expected={key:tuple(bounds) for grade, elements in config["grade_bounds"].items() for element,bounds in elements.items() for key in [(grade,element)]},
                required_by_grade={grade:tuple(elements) for grade,elements in config["grade_bounds"].items()},
                blend_support={grade:blending.ratio_support(archive.records,config["day"],grade=grade) for grade in config["grade_bounds"]})


def adjudicate_heats(ctx, effective, frozen):
    """逐炉裁决回炉料配比。已交割炉次不采用上游更新，保持原记录。"""
    config=ctx["config"]
    verdicts={}
    for heat in sorted(ctx["samples_by_heat"]):
        material=ctx["by_heat"].get(heat)
        heat_frozen=heat in frozen
        if material is None:
            continue
        if material["blocked"]:
            verdicts[heat]=blending.BlendVerdict(heat,material["grade"],material["reclaim_ratio"],
                                                 ctx["blend_support"].get(material["grade"],()),None,
                                                 blending.HELD,blending.MATERIAL_BLOCKED,None,(),heat_frozen)
            continue
        grade=material["grade"]
        required=ctx["required_by_grade"][grade]
        samples=ctx["samples_by_heat"][heat]
        absent=[element for element in required if element not in samples]
        upstream=material["reclaim_ratio"] if heat_frozen else effective.get(heat,material["reclaim_ratio"])

        def assess(ratio, *, _heat=heat, _grade=grade, _material=material, _samples=samples, _absent=absent):
            elements=[]
            for element in required:
                if element in _absent:
                    state=ctx["lab_stops"].get((_heat,element),"关联成分化验不完整")
                    elements.append(dict(element=element,state=state,feasible=False,deficit=0.0,space=0.0,
                                         risk=0.0,predicted=None,low=None,high=None,distance=None,drift=None,
                                         pre_pct=None,spread=None,required_units=0,safe_units=0))
                else:
                    item=element_assessment(fit=ctx["estimates"][_grade,element][0],
                                            evidence=ctx["estimates"][_grade,element][1],sample=_samples[element],
                                            grade=_grade,element=element,ratio=ratio,mass_kg=_material["mass_kg"],
                                            melt_temp=_material["melt_temp"],bounds=ctx["expected"][_grade,element],
                                            scale=config["scale"],settings=config)
                    if (_heat,element) in ctx["lab_stops"]:
                        item["state"]=ctx["lab_stops"][_heat,element]
                        item["feasible"]=False
                    elements.append(item)
            return elements

        verdicts[heat]=blending.adjudicate_blend(heat=heat,grade=grade,upstream=upstream,
                                                 support=ctx["blend_support"].get(grade,()),assess=assess,
                                                 frozen=heat_frozen)
    return verdicts


def _heat_rows(verdict, ctx):
    """为单炉生成元素级裁决行，供结算与回放复用。"""
    grade=verdict.grade
    required=ctx["required_by_grade"][grade]
    absent=[element for element in required if element not in ctx["samples_by_heat"][verdict.heat]]
    incomplete=bool(absent)
    shown={}
    if verdict.candidates:
        shown={item["element"]:item for item in verdict.candidates[-1].elements}
    if verdict.state==blending.ADJUSTED:
        shown={item["element"]:item for item in next(item for item in verdict.candidates if item.ratio==verdict.ratio).elements}
    out=[]
    for element in required:
        item=shown.get(element,{})
        sample=ctx["samples_by_heat"][verdict.heat].get(element)
        pre_pct=round(sample["pre_pct"],5) if sample is not None else None
        lookup=dict(pre_pct=pre_pct,
                    predicted=round(item["predicted"],5) if item.get("predicted") is not None else None,
                    low=item.get("low"),high=item.get("high"),
                    reclaim_ratio=round(verdict.ratio,5) if verdict.state==blending.ADJUSTED and verdict.ratio is not None else None,
                    blend_state=verdict.state)
        if verdict.state==blending.ADJUSTED:
            reason=None
        elif (verdict.heat,element) in ctx["lab_stops"]:
            reason=ctx["lab_stops"][verdict.heat,element]
        elif incomplete:
            reason="关联成分化验不完整"
        else:
            reason=item.get("state") or verdict.reason or blending.HELD
        out.append(dict(element=element,item=item,lookup=lookup,reason=reason))
    return out


def settle(ctx, verdicts, capacity, applied, pinned=None):
    """在已裁决配比上重算估算、预留与交割。

    ``pinned`` 为已交割炉次的基线记录。冻结炉次仍按冻结配比复算残差与风险
    证据（与基线一致），但最终预留行直接沿用原记录，并预先占用对应额度与
    元素上限，避免重跑改变已交割结论。
    """
    config=ctx["config"]
    pinned=pinned or {}
    work=[]
    lookup={}
    pending_rows=[]
    pinned_rows=[]
    fit_records=[]
    tolerance_records=[]
    pinned_spend={}
    for heat,record in pinned.items():
        for row in record["rows"]:
            pinned_rows.append(row)
            lookup[heat,row["element"]]=record["lookup"][row["element"]]
        for element,units in record["spend"].items():
            pinned_spend[element]=pinned_spend.get(element,0)+units
    for heat in sorted(verdicts):
        verdict=verdicts[heat]
        grade=verdict.grade
        material=ctx["by_heat"][heat]
        frozen=heat in pinned
        for entry in _heat_rows(verdict,ctx):
            element=entry["element"]; item=entry["item"]
            lookup[heat,element]=entry["lookup"]
            if not frozen and verdict.state==blending.ADJUSTED:
                work.append(dict(heat=heat,element=element,grade=grade,state=item["state"],deficit=item["deficit"],
                                 space=item["space"],mass_kg=material["mass_kg"],priority=item["risk"]))
            elif not frozen:
                pending_rows.append(dict(heat=heat,element=element,grade=grade,approved_units=0,reason=entry["reason"]))
            if item.get("predicted") is not None:
                fit_records.append(dict(炉次=heat,元素=element,模型样本=ctx["estimates"][grade,element][0].examples,
                                        终检估算=round(item["predicted"],4),置信距离=round(item["distance"],3),
                                        历史偏移=round(item["drift"],4),核定配比=verdict.ratio))
                tolerance_records.append(dict(炉次=heat,支持样本=ctx["estimates"][grade,element][1].support,
                                              element=element,low=item["low"],high=item["high"],predicted=round(item["predicted"],5),
                                              deficit=item["deficit"],space=item["space"],risk=item["risk"],
                                              state=item["state"],核定配比=verdict.ratio))
    remaining_capacity=max(0,capacity-sum(pinned_spend.values()))
    remaining_scale={element:{**rules,"limit":max(0,rules["limit"]-pinned_spend.get(element,0))}
                     for element,rules in config["scale"].items()}
    formal=dosing.inspect(work)
    verdict, used=dosing.correction_plan(formal.records,remaining_scale,remaining_capacity)
    planned={(row["heat"],row["element"]) for row in verdict} | {(row["heat"],row["element"]) for row in pending_rows} | {(row["heat"],row["element"]) for row in pinned_rows}
    verdict=pinned_rows+verdict+pending_rows
    for heat, elements in sorted(ctx["visible_pairs"].items()):
        material=ctx["by_heat"].get(heat)
        for element in sorted(elements):
            if (heat,element) in planned:
                continue
            reason="料批凭证待查" if material is None or material["blocked"] else ctx["lab_stops"].get((heat,element),"化验复测不一致")
            verdict.append(dict(heat=heat,element=element,grade="—" if material is None else material["grade"],approved_units=0,reason=reason))
    final=finishing.verify_release(ctx["input_release"].records,verdict,ctx["expected"],config["day"])
    handover, unlinked=finishing.status_by_element(ctx["expected"],verdict,final)
    readiness=finishing.handover_totals(handover)
    rows=[dict(line,**lookup.get((line["heat"],line["element"]),{})) for line in sorted(verdict,key=lambda row:(row["heat"],row["element"]))]
    reserved=sum(pinned_spend.values())+sum(used.values())
    delivered={row.heat for row in handover if row.reason=="可交割"}
    blend_records=[verdicts[heat].evidence() for heat in sorted(verdicts)]
    return dict(
        metrics={"可交割炉次":readiness["交割通过"],"复验预留单位":reserved,
                 "待交割炉次":readiness["总炉次"]-readiness["交割通过"],"有效化验组":len(ctx["measurements"]),
                 "核定配比炉次":sum(1 for item in verdicts.values() if item.state==blending.ADJUSTED),
                 "整炉挂起炉次":sum(1 for item in verdicts.values() if item.state==blending.HELD)},
        columns={"heat":"炉次","grade":"牌号","element":"合金元素","pre_pct":"炉前测值（%）","predicted":"估计终检（%）",
                 "low":"区间下界","high":"区间上界","approved_units":"预留台架单位","reclaim_ratio":"核定回炉料配比",
                 "blend_state":"配比裁决","reason":"处置"},
        rows=rows,
        series=[dict(label=line["heat"]+"/"+line["element"],value=line["predicted"]) for line in rows if line.get("predicted") is not None][:16],
        stages=[
            workstep("化验记录",f"{len(ctx['measurements'])} 组双化验可用，排除 {len(ctx['bad_lab'])+len(ctx['input_assays'].rejected)} 条",
                     ctx["measurements"]+ctx["bad_lab"]+[record.evidence() for record in ctx["lab_reviews"]]),
            workstep("料批追踪",f"确认 {len(ctx['material_index'])} 炉称重单",
                     list(ctx["by_heat"].values())+ctx["bad_material"]+ctx["approved_certificates"]+ctx["certificate_alerts"]+ctx["certificate_errors"]+ctx["cert_totals"]),
            workstep("残差识别",f"独立拟合 {len(ctx['estimates'])} 个牌号元素组合",
                     fit_records+prediction.control_variance(ctx["saved_trials"])+ctx["skipped_trials"]),
            workstep("风险分级",f"复核 {len(tolerance_records)} 条置信范围",tolerance_records),
            workstep("称料纠偏",f"台架预留 {reserved}，当班额度 {capacity}，整炉挂起 {sum(1 for item in verdicts.values() if item.state==blending.HELD)}",
                     blend_records+rows),
            workstep("炉前交割",f"全部成分通过 {readiness['交割通过']} 炉",final+[item.evidence() for item in handover]+unlinked)],
        readiness=readiness,
        archive_replay=[item.evidence() for item in ctx["saved_trials"]],
        blend=blend_records,
        delivered=tuple(sorted(delivered)),
        audit_id=finishing.proof_signature({**config,"selected_cap":capacity,"upstream":applied},
                                           [part[1] for part in ctx["batches"]],final))


def _heat_records(result):
    """抽取已交割炉次的完整记录，用于在上游更新后保持原结论。"""
    records={}
    for heat in result["delivered"]:
        rows=[dict(line) for line in result["rows"] if line["heat"]==heat]
        lookup={row["element"]:dict(pre_pct=row.get("pre_pct"),predicted=row.get("predicted"),low=row.get("low"),
                                    high=row.get("high"),reclaim_ratio=row.get("reclaim_ratio"),blend_state=row.get("blend_state"))
                for row in rows}
        spend={}
        for row in rows:
            spend[row["element"]]=spend.get(row["element"],0)+row["approved_units"]
        records[heat]=dict(rows=rows,lookup=lookup,spend=spend)
    return records


def _evaluate(config, batches, capacity, upstream, pinned=None):
    ctx=prepare(config,batches)
    saved,skipped=prediction.held_heat_paths(ctx["archive"].records,first_day=config["day"]-config["replay_days"],
                                             final_day=config["day"],allowance=config["ridge"])
    ctx["saved_trials"]=saved
    ctx["skipped_trials"]=skipped
    frozen=frozenset(pinned or {})
    effective={heat:blending.validated_ratio(value) for heat,value in (upstream or {}).items() if heat not in frozen}
    verdicts=adjudicate_heats(ctx,effective,frozen)
    return settle(ctx,verdicts,capacity,effective,pinned=pinned)


def run(capacity: int | None = None, *, upstream: dict | None = None) -> dict:
    """执行一班纠偏。

    ``upstream`` 为告示的上游回炉料配比（炉次→配比）。给出更新时先按原始口径
    交割一次，据此冻结已交割炉次；随后只对未交割炉次按新配比重算终检估算、
    台架预留与交割结论。重复提交同一更新得到同一结论与指纹。
    """
    config=loads((ROOT/"configs"/"release_shift.json").read_text(encoding="utf-8"))
    total_allowance=config["capacity"] if capacity is None else capacity
    if not 1<=total_allowance<=100:
        raise ValueError("CORRECTION_LIMIT_RANGE")
    batches=[read_assay_file(name) for name in SOURCES]
    baseline=_evaluate(config,batches,total_allowance,{})
    if not upstream:
        return baseline
    pinned=_heat_records(baseline)
    return _evaluate(config,batches,total_allowance,upstream,pinned=pinned)