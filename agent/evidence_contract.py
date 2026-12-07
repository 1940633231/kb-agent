"""证据义务：逐项检查每个必需的公司/年份/指标。

旧的评分器只回答“覆盖率是否够高？”。当多公司或多年份答案的总命中数正确、
却缺少某个必需槽位时，它仍可能判通过。本模块把问题转成一份小契约，
并对每项义务独立评分。
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from agent.grading import (
    METRIC_TERM_ALIASES,
    company_mentioned,
    company_position,
    extract_facets,
    normalize,
)
from agent.grounding import extract_numbers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_REGISTRY = PROJECT_ROOT / "data" / "docs" / "annual_reports" / "metadata.json"

EXPECTED_KINDS = {
    "single_value",
    "multi_value",
    "calculation_input",
    "refusal",
    "comparison",
}

CALCULATION_MARKERS = (
    "增加", "减少", "差额", "相差", "比例", "占比", "较上年", "同比",
)
EXTERNAL_MARKET_TERMS = (
    "收盘价", "总市值", "现货价", "股价", "成交量", "涨跌幅",
)
CALIBER_MARKERS = (
    "合并", "母公司", "主要会计数据", "利润表", "资产负债表",
    "分产品", "分地区", "分季度",
)


@dataclass(frozen=True)
class EvidenceObligation:
    obligation_id: str
    company: Optional[str]
    year: Optional[int]
    metric: Optional[str]
    expected_kind: str
    expected_value: Any = None
    required: bool = True
    source_scope: str = "annual_report"
    route_ids: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.expected_kind not in EXPECTED_KINDS:
            raise ValueError("unsupported expected_kind: {}".format(self.expected_kind))

    def as_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["route_ids"] = list(self.route_ids)
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EvidenceObligation":
        return cls(
            obligation_id=str(payload["obligation_id"]),
            company=payload.get("company"),
            year=int(payload["year"]) if payload.get("year") is not None else None,
            metric=payload.get("metric"),
            expected_kind=str(payload.get("expected_kind") or "single_value"),
            expected_value=payload.get("expected_value"),
            required=bool(payload.get("required", True)),
            source_scope=str(payload.get("source_scope") or "annual_report"),
            route_ids=tuple(payload.get("route_ids") or ()),
        )


@dataclass(frozen=True)
class RetrievalRoute:
    """检索前路由：限定到某个公司/年份的文档集合。"""

    query_id: str
    query: str
    obligation_ids: tuple[str, ...] = field(default_factory=tuple)
    document_ids: tuple[str, ...] = field(default_factory=tuple)
    company: Optional[str] = None
    year: Optional[int] = None
    metrics: tuple[str, ...] = field(default_factory=tuple)
    #: 仅用于检索的文本。``query`` 保留原始问题，使 route 语义、
    #: 重试改写与报告输出保持不变。
    search_query: Optional[str] = None
    #: 仅当问题没有公司/年份 facet、回退到旧的全语料查询时为 True。
    #: 有公司/年份路由但无匹配文档的情况有意不同：不得检索整个语料。
    unrouted: bool = False

    def as_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["obligation_ids"] = list(self.obligation_ids)
        payload["document_ids"] = list(self.document_ids)
        payload["metrics"] = list(self.metrics)
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RetrievalRoute":
        return cls(
            query_id=str(payload.get("query_id") or "route-1"),
            query=str(payload.get("query") or "").strip(),
            obligation_ids=tuple(
                str(item) for item in payload.get("obligation_ids") or []
            ),
            document_ids=tuple(
                str(item) for item in payload.get("document_ids") or []
            ),
            company=payload.get("company"),
            year=int(payload["year"]) if payload.get("year") is not None else None,
            metrics=tuple(str(item) for item in payload.get("metrics") or []),
            search_query=payload.get("search_query") or None,
            unrouted=bool(payload.get("unrouted", False)),
        )


def _load_document_facets() -> Dict[str, Dict[str, Any]]:
    try:
        registry = json.loads(REPORTS_REGISTRY.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 缺少语料登记时仍可用命中元数据
        return {}
    facets: Dict[str, Dict[str, Any]] = {}
    for entry in registry.get("documents") or []:
        document_id = "{}-{}".format(entry.get("ts_code"), entry.get("year"))
        facets[document_id] = {
            "company": entry.get("company"),
            "year": int(entry.get("year")),
            "ts_code": entry.get("ts_code"),
        }
    return facets


DOCUMENT_FACETS = _load_document_facets()


def _document_ids_for_scope(company: Optional[str],
                            year: Optional[int]) -> tuple[str, ...]:
    if company and year is not None:
        return tuple(sorted(
            document_id
            for document_id, facets in DOCUMENT_FACETS.items()
            if facets.get("company") == company
            and facets.get("year") is not None
            and int(facets["year"]) == int(year)
        ))
    if company:
        return tuple(sorted(
            document_id
            for document_id, facets in DOCUMENT_FACETS.items()
            if facets.get("company") == company
        ))
    if year is not None:
        return tuple(sorted(
            document_id
            for document_id, facets in DOCUMENT_FACETS.items()
            if facets.get("year") is not None
            and int(facets["year"]) == int(year)
        ))
    return ()


def _route_query(question: str, company: Optional[str], year: Optional[int],
                 metrics: Sequence[str], *, single_route: bool) -> str:
    if single_route and question.strip():
        return question.strip()
    expanded: List[str] = []
    for metric in metrics:
        expanded.append(metric)
        # 只带一个主别名：既覆盖年报的其他写法（营业收入/营业总收入、
        # 研发费用/研发投入），又不至于把查询稀释成同义词列表。
        expanded.extend(METRIC_TERM_ALIASES.get(metric, ())[:1])
    metric_text = "、".join(dict.fromkeys(expanded))
    hints = []
    for metric in metrics:
        if any(token in metric for token in ("净利润", "营业收入", "营业总收入")):
            hints.extend(("主要会计数据", "合并利润表"))
        elif "资产" in metric:
            hints.extend(("主要会计数据", "合并资产负债表"))
        elif "现金流" in metric:
            hints.extend(("主要会计数据", "合并现金流量表"))
        elif any(token in metric for token in ("研发", "销售费用")):
            hints.append("财务报表附注")
    return " ".join(part for part in (
        company,
        "{}年".format(year) if year is not None else "",
        metric_text,
        " ".join(dict.fromkeys(hints)),
        "年度报告",
    ) if part).strip()


def _search_query_with_aliases(question: str,
                               metrics: Sequence[str]) -> Optional[str]:
    """单 route 时只把指标别名拼进检索词，不改写 route.query。

    单公司单年份只有一个 route，`_route_query` 会原样返回问题；如果问题里的
    指标写法与年报不一致（"研发投入" vs "研发费用"），检索会漏掉真正的表格。
    这里只追加一个主别名、不追加章节提示，避免把查询稀释成同义词列表，
    也避免把"年度报告"这类词带进来改变既有召回行为。
    """
    base = (question or "").strip()
    if not base:
        return None
    aliases: List[str] = []
    for metric in metrics:
        for alias in METRIC_TERM_ALIASES.get(metric, ())[:1]:
            if alias and alias not in base and alias not in aliases:
                aliases.append(alias)
    if not aliases:
        return None
    return "{} {}".format(base, " ".join(aliases))


def build_initial_routes(
        question: str,
        obligations: Iterable[EvidenceObligation | Dict[str, Any]],
        facets: Optional[Dict[str, Any]] = None
        ) -> List[RetrievalRoute]:
    """把非拒答义务按公司/年份分组并绑定文档 ID。

    路由顺序沿用义务顺序（公司为主、年份为辅），
    从而保持 trace 的确定性，并与证据契约一致。
    """
    parsed = [
        item if isinstance(item, EvidenceObligation)
        else EvidenceObligation.from_dict(item)
        for item in obligations or []
    ]
    groups: Dict[tuple[Optional[str], Optional[int], Optional[str]],
                 List[EvidenceObligation]] = {}
    for obligation in parsed:
        if obligation.expected_kind == "refusal":
            continue
        key = (obligation.company, obligation.year, obligation.metric)
        groups.setdefault(key, []).append(obligation)
    if not groups:
        return []

    def group_order(item):
        company, year, metric = item[0]
        position = company_position(question, company) if company else len(question) + 1
        metric_position = question.find(metric) if metric else len(question) + 1
        if metric_position < 0:
            metric_position = len(question) + 1
        return position, year if year is not None else 9999, metric_position

    drafts: List[Dict[str, Any]] = []
    for (company, year, metric), items in sorted(
            groups.items(), key=group_order):
        metrics: List[str] = [metric] if metric else []
        document_ids = _document_ids_for_scope(company, year)
        unrouted = company is None and year is None
        drafts.append({
            "obligation_ids": tuple(item.obligation_id for item in items),
            "document_ids": document_ids,
            "company": company,
            "year": year,
            "metrics": tuple(metrics),
            "unrouted": unrouted,
        })

    single_route = len(drafts) == 1
    routes: List[RetrievalRoute] = []
    for index, draft in enumerate(drafts, start=1):
        query = _route_query(
            question,
            draft["company"],
            draft["year"],
            draft["metrics"],
            single_route=single_route,
        )
        search_query = None
        if single_route and not draft["unrouted"] and draft["metrics"]:
            search_query = _search_query_with_aliases(
                question, draft["metrics"])
        routes.append(RetrievalRoute(
            query_id="route-{}".format(index),
            query=query,
            search_query=search_query,
            **draft,
        ))
    return routes


def bind_routes_to_obligations(
        obligations: Iterable[EvidenceObligation | Dict[str, Any]],
        routes: Iterable[RetrievalRoute | Dict[str, Any]],
        ) -> List[Dict[str, Any]]:
    """返回附带实际 route ID 的义务字典。"""
    parsed_routes = [
        item if isinstance(item, RetrievalRoute)
        else RetrievalRoute.from_dict(item)
        for item in routes or []
    ]
    route_ids: Dict[str, List[str]] = {}
    for route in parsed_routes:
        for obligation_id in route.obligation_ids:
            route_ids.setdefault(obligation_id, []).append(route.query_id)

    bound: List[Dict[str, Any]] = []
    for item in obligations or []:
        obligation = (
            item if isinstance(item, EvidenceObligation)
            else EvidenceObligation.from_dict(item)
        )
        payload = obligation.as_dict()
        payload["route_ids"] = route_ids.get(obligation.obligation_id, [])
        bound.append(payload)
    return bound


def group_obligations_by_document(
        obligations: Iterable[EvidenceObligation | Dict[str, Any]]
        ) -> Dict[str, List[EvidenceObligation]]:
    """把每个已映射的年报文档对应到其必需义务。"""
    groups: Dict[str, List[EvidenceObligation]] = {}
    for item in obligations or []:
        obligation = (
            item if isinstance(item, EvidenceObligation)
            else EvidenceObligation.from_dict(item)
        )
        if obligation.expected_kind == "refusal":
            continue
        for document_id in _document_ids_for_scope(
                obligation.company, obligation.year):
            groups.setdefault(document_id, []).append(obligation)
    return groups


def route_for_missing_obligations(
        question: str,
        missing_obligations: Iterable[EvidenceObligation | Dict[str, Any]],
        routes: Iterable[RetrievalRoute | Dict[str, Any]],
        rewritten_queries: Optional[Sequence[str]] = None,
        ) -> List[RetrievalRoute]:
    """保持原有文档范围，只重试缺失的槽位。"""
    missing = [
        item if isinstance(item, EvidenceObligation)
        else EvidenceObligation.from_dict(item)
        for item in missing_obligations or []
        if (item.get("expected_kind") if isinstance(item, dict)
            else item.expected_kind) != "refusal"
    ]
    if not missing:
        return []
    missing_by_id = {item.obligation_id: item for item in missing}
    missing_ids = set(missing_by_id)
    parsed_routes = [
        item if isinstance(item, RetrievalRoute)
        else RetrievalRoute.from_dict(item)
        for item in routes or []
    ]
    if not parsed_routes:
        parsed_routes = build_initial_routes(question, missing)

    query_candidates = [
        str(query).strip() for query in rewritten_queries or []
        if str(query).strip()
    ]
    retry_routes: List[RetrievalRoute] = []
    for route in parsed_routes:
        obligation_ids = tuple(
            obligation_id for obligation_id in route.obligation_ids
            if obligation_id in missing_ids
        )
        if not obligation_ids:
            continue
        metrics: List[str] = []
        for obligation_id in obligation_ids:
            metric = missing_by_id[obligation_id].metric
            if metric and metric not in metrics:
                metrics.append(metric)

        matched_queries = [
            query for query in query_candidates
            if (not route.company or company_mentioned(query, route.company))
            and (route.year is None or str(route.year) in query)
            and (
                not metrics
                or any(metric in query for metric in metrics)
            )
        ]
        query = " ".join(dict.fromkeys(matched_queries)).strip()
        if not query:
            query = _route_query(
                question, route.company, route.year, metrics,
                single_route=False)
        retry_routes.append(RetrievalRoute(
            query_id=route.query_id,
            query=query,
            obligation_ids=obligation_ids,
            document_ids=route.document_ids,
            company=route.company,
            year=route.year,
            metrics=tuple(metrics),
            unrouted=route.unrouted,
        ))
    return retry_routes


def _kind_for_question(question: str, company_count: int,
                       year_count: int, metric_count: int) -> str:
    if not company_count:
        return "refusal"
    if any(marker in question for marker in CALCULATION_MARKERS):
        return "calculation_input"
    if company_count > 1:
        return "comparison"
    if year_count > 1 or metric_count > 1:
        return "multi_value"
    return "single_value"


def _metrics_by_company(question: str, companies: List[str],
                        metrics: List[str]) -> Dict[str, List[str]]:
    """把指标分配到它所在的公司子句。

    跨公司问题可能把不同指标与不同公司配对（例如“A 的研发费用与 B 的研发投入合计”）。
    若做完整笛卡尔积，会要求四个槽位，而实际只请求了两个。
    """
    if len(companies) <= 1 or len(metrics) <= 1:
        return {company: list(metrics) for company in companies}
    positions = {
        company: company_position(question, company)
        for company in companies
    }
    ordered = sorted(companies, key=lambda item: positions[item])
    assigned: Dict[str, List[str]] = {}
    for index, company in enumerate(ordered):
        start = max(0, positions[company])
        end = (positions[ordered[index + 1]]
               if index + 1 < len(ordered) else len(question))
        clause = question[start:end]
        matched = [metric for metric in metrics if metric in clause]
        assigned[company] = matched
    if any(assigned.values()):
        for company in companies:
            if not assigned.get(company):
                assigned[company] = list(metrics)
    else:
        assigned = {company: list(metrics) for company in companies}
    return assigned


def _contract_metrics(question: str, metrics: Sequence[str]) -> List[str]:
    """丢弃不支持的子句，同时保留有意义的指标限定词。

    ``extract_facets`` 会有意保留诸如“茅台酒”这样的未知词，以便证据契约
    能保留产品限定词。同样的回退也会捕获口语化子句（“另外给出苹果公司”）
    以及年报无法提供的行情类请求。这些词不得被合并进本来有效的财务指标。
    """
    cleaned: List[str] = []
    for metric in metrics or []:
        text = str(metric or "").strip()
        if not text:
            continue
        if any(term in text for term in EXTERNAL_MARKET_TERMS):
            continue
        if text.endswith("公司"):
            continue
        # 语料之外的实体紧跟年份时属于口语化子句，不是指标限定词（“字节跳动2024年研发费用”）。
        if re.search(
                re.escape(text) + r"\s*20\d{2}\s*年", question or ""):
            continue
        if text not in cleaned:
            cleaned.append(text)
    return cleaned


def _group_metric_slots(question: str, company: str,
                        metrics: List[str]) -> List[Optional[str]]:
    if len(metrics) <= 1:
        return list(metrics) or [None]
    start = max(0, company_position(question, company))
    next_positions = [
        position for position in (
            question.find(other) for other in _known_companies()
            if other != company
        ) if position > start
    ]
    end = min(next_positions) if next_positions else len(question)
    clause = question[start:end]
    separate = any(marker in clause for marker in ("与", "和", "、", "及", "分别"))
    separate = separate or any(marker in question for marker in CALCULATION_MARKERS)
    if separate:
        return list(metrics)
    return [" + ".join(metrics)]


def _known_companies() -> List[str]:
    return sorted({
        item.get("company") for item in DOCUMENT_FACETS.values()
        if item.get("company")
    }, key=len, reverse=True)


def scope_supported_by_corpus(
        question: str,
        facets: Optional[Dict[str, List[str]]] = None
        ) -> bool:
    """问题点名的公司/年份组合是否存在于语料中。"""
    facets = facets or extract_facets(question)
    companies = [str(item) for item in facets.get("companies") or []]
    years = [int(item) for item in facets.get("years") or []]
    if not companies:
        return False
    company_slots: Sequence[Optional[str]] = companies
    year_slots: Sequence[Optional[int]] = years or [None]
    return any(
        _document_ids_for_scope(company, year)
        for company in company_slots
        for year in year_slots
    )


def build_obligations(question: str,
                      facets: Optional[Dict[str, List[str]]] = None
                      ) -> List[EvidenceObligation]:
    """为每个公司/年份/指标组合推导一个必需证据槽位。"""
    facets = facets or extract_facets(question)
    companies = [str(item) for item in facets.get("companies") or []]
    years = [int(item) for item in facets.get("years") or []]
    metrics = _contract_metrics(
        question,
        [str(item) for item in facets.get("keywords") or []]
    )

    if not companies and not years:
        return []
    if not companies:
        return [EvidenceObligation(
            obligation_id="obligation-1",
            company=None,
            year=years[0] if len(years) == 1 else None,
            metric=metrics[0] if metrics else None,
            expected_kind="refusal",
            route_ids=("route-1",),
        )]

    company_slots: Sequence[Optional[str]] = companies or [None]
    year_slots: Sequence[Optional[int]] = years or [None]
    metrics_for_company = _metrics_by_company(question, companies, metrics)
    kind = _kind_for_question(question, len(companies), len(years), len(metrics))
    obligations: List[EvidenceObligation] = []
    for company in company_slots:
        metric_slots: Sequence[Optional[str]] = (
            _group_metric_slots(question, company, metrics_for_company.get(
                company, metrics))
            if company else (list(metrics) or [None])
        )
        for year in year_slots:
            for metric in metric_slots:
                index = len(obligations) + 1
                route_id = "route-{}".format(index)
                obligations.append(EvidenceObligation(
                    obligation_id="obligation-{}".format(index),
                    company=company,
                    year=year,
                    metric=metric,
                    expected_kind=kind,
                    route_ids=(route_id,),
                ))
    return obligations


def build_evidence_contract(question: str,
                            facets: Optional[Dict[str, List[str]]] = None
                            ) -> Dict[str, Any]:
    obligations = build_obligations(question, facets=facets)
    return {
        "obligations": [item.as_dict() for item in obligations],
        "required_count": sum(1 for item in obligations if item.required),
        "refusal_expected": bool(obligations) and all(
            item.expected_kind == "refusal" for item in obligations
        ),
    }


def obligation_query(obligation: EvidenceObligation | Dict[str, Any]) -> str:
    item = (obligation if isinstance(obligation, EvidenceObligation)
            else EvidenceObligation.from_dict(obligation))
    return " ".join(part for part in (
        item.company,
        "{}年".format(item.year) if item.year else "",
        item.metric,
        "年度报告",
    ) if part).strip()


def queries_for_obligations(
        obligations: Iterable[EvidenceObligation | Dict[str, Any]],
        max_queries: int = 8) -> List[str]:
    queries: List[str] = []
    for obligation in obligations or []:
        item = (obligation if isinstance(obligation, EvidenceObligation)
                else EvidenceObligation.from_dict(obligation))
        if item.expected_kind == "refusal":
            continue
        query = obligation_query(item)
        if query and query not in queries:
            queries.append(query)
    return queries[:max_queries]


def _hit_facets(hit: Dict[str, Any]) -> Dict[str, Any]:
    metadata = hit.get("metadata") or {}
    document_id = str(hit.get("document_id") or metadata.get("document_id") or "")
    derived = DOCUMENT_FACETS.get(document_id) or {}
    year_value = metadata.get("year", derived.get("year"))
    try:
        year = int(year_value) if year_value is not None else None
    except (TypeError, ValueError):
        year = None
    return {
        "document_id": document_id,
        "company": metadata.get("company") or derived.get("company"),
        "year": year,
    }


def hit_matches_obligation(hit: Dict[str, Any],
                           obligation: EvidenceObligation) -> bool:
    facets = _hit_facets(hit)
    if obligation.company and facets.get("company") != obligation.company:
        return False
    if obligation.year and facets.get("year") != obligation.year:
        return False
    if obligation.metric:
        content = normalize(hit.get("content") or "")
        metric_terms = [
            term.strip() for term in obligation.metric.split("+")
            if term.strip()
        ]
        def has_metric_with_number(term: str) -> bool:
            variants = (term,) + METRIC_TERM_ALIASES.get(term, ())
            for variant in variants:
                normalized = normalize(variant)
                for match in re.finditer(re.escape(normalized), content):
                    window = content[
                        max(0, match.start() - 120):match.end() + 160]
                    for number in re.finditer(
                            r"-?\d[\d,]{2,}(?:\.\d+)?", window):
                        plain = number.group(0).replace(",", "").rstrip(".")
                        if (len(plain) == 4 and plain.isdigit()
                                and 1900 <= int(plain) <= 2100):
                            continue
                        return True
            return False

        if not metric_terms or not all(
                has_metric_with_number(term) for term in metric_terms):
            return False
    if not obligation.company and not obligation.year and not obligation.metric:
        return False
    return True


def obligation_match_quality(hit: Dict[str, Any],
                             obligation: EvidenceObligation) -> float | None:
    """按指标/表格行的证据质量给已匹配的 chunk 排序。

    同一份文档可能在多张表格或正文段落里包含所需指标。首次粗匹配未必是
    答案所需的精确行。优先使用问题中的指标写法而非别名、类表格的局部上下文、
    较短的指标到数字距离，最后以更靠前的原文偏移作为确定性的并列取舍。
    """
    if not hit_matches_obligation(hit, obligation):
        return None
    content = normalize(hit.get("content") or "")
    metric = str(obligation.metric or "")
    terms = [metric]
    terms.extend(METRIC_TERM_ALIASES.get(metric, ()))
    exact = normalize(metric)
    table_markers = (
        "主要会计数据", "合并利润表", "合并资产负债表", "财务报表附注",
        "利润表", "资产负债表", "附注", "单位", "项目",
    )
    best = -1.0
    for term in terms:
        normalized = normalize(term)
        if not normalized:
            continue
        position = content.find(normalized)
        if position < 0:
            continue
        tail = content[position + len(normalized):position + len(normalized) + 180]
        number = re.search(r"-?\d[\d,]{2,}(?:\.\d+)?", tail)
        if number is None:
            continue
        local = content[max(0, position - 100):position + 300]
        marker_bonus = sum(25 for marker in table_markers
                           if normalize(marker) in local)
        numeric_density = min(
            len(re.findall(r"-?\d[\d,]{2,}(?:\.\d+)?", local)), 8
        )
        exact_bonus = 120 if normalized == exact else 0
        distance_penalty = min(number.start(), 180)
        start_offset = int(hit.get("start_offset") or 0)
        score = (
            1000 - distance_penalty + marker_bonus + numeric_density * 6
            + exact_bonus - min(start_offset / 10000, 20)
        )
        best = max(best, score)
    return best if best >= 0 else None


def _route_ids(hit: Dict[str, Any]) -> List[str]:
    raw = hit.get("retrieval_routes") or hit.get("route_ids") or []
    if isinstance(raw, str):
        raw = [raw]
    return sorted({str(item) for item in raw if str(item).strip()})


def _ambiguous_calibers(hits: List[Dict[str, Any]],
                        metric: Optional[str]) -> Dict[str, Any]:
    """只标记那些带有不同显式口径的重复指标提及。

    普通表格行常同时包含本期与上年列，这本身并不构成歧义。
    我们要求同一指标在同一 chunk 中至少出现两次，且附近文本带有不同的
    报表/分部标识，才把该义务视为有歧义。
    """
    metric_text = normalize(metric or "")
    if not metric_text:
        return {"ambiguous": False}
    for hit in hits:
        flat = normalize(hit.get("content") or "")
        positions = [
            match.start()
            for match in re.finditer(re.escape(metric_text), flat)
        ]
        if len(positions) < 2:
            continue
        markers_by_position: List[List[str]] = []
        values: List[str] = []
        for position in positions:
            context = flat[max(0, position - 24):position + 80]
            markers_by_position.append([
                marker for marker in CALIBER_MARKERS if marker in context
            ])
            values.extend(extract_numbers(context))
        distinct_markers = {
            marker for markers in markers_by_position for marker in markers
        }
        if len(distinct_markers) >= 2 and len(set(values)) >= 2:
            document_id = _hit_facets(hit).get("document_id")
            return {
                "ambiguous": True,
                "document_id": document_id,
                "values": list(dict.fromkeys(values))[:4],
                "markers": sorted(distinct_markers),
            }
    return {"ambiguous": False}


def assess_obligations(
        hits: List[Dict[str, Any]],
        obligations: Iterable[EvidenceObligation | Dict[str, Any]],
        question: str = "") -> Dict[str, Any]:
    parsed = [
        item if isinstance(item, EvidenceObligation)
        else EvidenceObligation.from_dict(item)
        for item in obligations or []
    ]
    results: List[Dict[str, Any]] = []
    for obligation in parsed:
        if obligation.expected_kind == "refusal":
            results.append({
                **obligation.as_dict(),
                "status": "refusal",
                "matched_chunks": [],
                "matched_documents": [],
                "routes": [],
                "reason": "question names no supported company",
            })
            continue

        matched = [hit for hit in hits or []
                   if hit_matches_obligation(hit, obligation)]
        matched.sort(
            key=lambda hit: obligation_match_quality(hit, obligation) or 0.0,
            reverse=True,
        )
        documents = sorted({
            _hit_facets(hit).get("document_id") for hit in matched
            if _hit_facets(hit).get("document_id")
        })
        routes = sorted({route for hit in matched for route in _route_ids(hit)})
        status = "covered" if matched else "missing"
        reason = "evidence slot covered" if matched else "missing evidence slot"

        if matched:
            ambiguity = _ambiguous_calibers(matched, obligation.metric)
            if ambiguity.get("ambiguous"):
                status = "ambiguous"
                reason = "same document has multiple candidate values for this metric"
                documents = sorted(set(documents) | {
                    str(ambiguity.get("document_id") or "")
                } - {""})

        results.append({
            **obligation.as_dict(),
            "status": status,
            "matched_chunks": [str(hit.get("chunk_id") or "") for hit in matched
                               if hit.get("chunk_id")],
            "matched_documents": documents,
            "routes": routes,
            "reason": reason,
        })

    covered = [item for item in results if item["status"] == "covered"]
    missing = [item for item in results if item["status"] == "missing"]
    ambiguous = [item for item in results if item["status"] == "ambiguous"]
    required = [item for item in results if item.get("required", True)]
    refusal_expected = bool(required) and all(
        item["status"] == "refusal" for item in required
    )
    return {
        "obligations": [item.as_dict() for item in parsed],
        "results": results,
        "covered": [item["obligation_id"] for item in covered],
        "missing": [item["obligation_id"] for item in missing],
        "ambiguous": [item["obligation_id"] for item in ambiguous],
        "coverage": round(len(covered) / len(required), 4) if required else 0.0,
        "passed": bool(required) and not missing and not ambiguous
        and not refusal_expected,
        "refusal_expected": refusal_expected,
    }


def assess_route_coverage(
        route_hits: Iterable[Dict[str, Any]],
        obligations: Iterable[EvidenceObligation | Dict[str, Any]]
        ) -> List[Dict[str, Any]]:
    coverage: List[Dict[str, Any]] = []
    parsed_obligations = [
        item if isinstance(item, EvidenceObligation)
        else EvidenceObligation.from_dict(item)
        for item in obligations or []
    ]
    for route in route_hits or []:
        route_obligation_ids = {
            str(item) for item in route.get("obligation_ids") or []
        }
        scoped_obligations = (
            [
                item for item in parsed_obligations
                if item.obligation_id in route_obligation_ids
            ]
            if route_obligation_ids else parsed_obligations
        )
        result = assess_obligations(route.get("hits") or [], scoped_obligations)
        coverage.append({
            "query_id": route.get("query_id"),
            "query": route.get("query"),
            "obligation_ids": sorted(route_obligation_ids),
            "returned": len(route.get("hits") or []),
            "covered": result["covered"],
            "missing": result["missing"],
            "ambiguous": result["ambiguous"],
        })
    return coverage


def preserve_obligation_evidence(
        hits: List[Dict[str, Any]],
        route_hits: Iterable[Dict[str, Any]],
        obligations: Iterable[EvidenceObligation | Dict[str, Any]]
        ) -> tuple[List[Dict[str, Any]], List[str]]:
    """追加能满足被全局 top-k 丢掉的义务的 route 候选。

    重排器在全局截断的候选池上工作，因此某条 route 可能包含某项义务的最佳
    chunk，而该 chunk 落在合并 top-k 之外。仅有全局覆盖并不够：同一文档里
    另一个 chunk 可能在正文中提到该指标，却并不包含精确的表格行。
    每项义务都保留一个按 route 排序的候选，即便当前全局命中已被视为“已覆盖”。
    """
    parsed = [
        item if isinstance(item, EvidenceObligation)
        else EvidenceObligation.from_dict(item)
        for item in obligations or []
    ]
    merged = list(hits or [])
    positions = {
        str(hit.get("chunk_id") or hit.get("vector_id")): index
        for index, hit in enumerate(merged)
    }
    added: List[str] = []
    routes = list(route_hits or [])
    for route in routes:
        route_obligation_ids = {
            str(item) for item in route.get("obligation_ids") or []
        }
        scoped = (
            [
                obligation for obligation in parsed
                if obligation.obligation_id in route_obligation_ids
            ]
            if route_obligation_ids else parsed
        )
        for obligation in scoped:
            candidates = [
                candidate for candidate in route.get("hits") or []
                if hit_matches_obligation(candidate, obligation)
            ]
            if not candidates:
                continue
            best = max(
                candidates,
                key=lambda candidate: (
                    obligation_match_quality(candidate, obligation) or 0.0
                ),
            )
            # 同时保留 route 的首个粗匹配和最高质量的表格行候选。
            # 直接替换前者曾引发回退：两个重叠的 chunk 各自代表不同口径的有效证据。
            selected = [candidates[0]]
            if (
                str(best.get("chunk_id") or best.get("vector_id"))
                != str(candidates[0].get("chunk_id")
                       or candidates[0].get("vector_id"))
            ):
                selected.append(best)
            for candidate in selected:
                key = str(candidate.get("chunk_id") or candidate.get("vector_id"))
                if key in positions:
                    current = merged[positions[key]]
                    if hit_matches_obligation(current, obligation):
                        continue
                    copied = dict(current)
                    copied.update(candidate)
                    copied["retrieval_routes"] = sorted(set(
                        current.get("retrieval_routes") or []
                    ) | set(candidate.get("retrieval_routes") or []))
                    copied["obligation_fill"] = obligation.obligation_id
                    merged[positions[key]] = copied
                    if obligation.obligation_id not in added:
                        added.append(obligation.obligation_id)
                    continue
                copied = dict(candidate)
                copied["obligation_fill"] = obligation.obligation_id
                merged.append(copied)
                positions[key] = len(merged) - 1
                if obligation.obligation_id not in added:
                    added.append(obligation.obligation_id)
    return merged, added
