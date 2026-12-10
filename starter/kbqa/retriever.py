"""检索：打分、按元数据过滤、取 top-k。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

from .aliases import _GENERIC_ENGLISH_TOKENS
from .entities import wants_historical
from .index import BM25Index, load_index
from .sanitize import sanitize
from .tokenizer import STOP_CHARS, STOP_WORDS, TOKEN_RUN, content_tokens, normalise, tokenize

ALIAS_WEIGHT = 0.6
#: 单字（“月”“日”“店”）在二元组的世界里基本是噪声，降权但不丢弃。
SINGLE_CHAR_WEIGHT = 0.3
#: 纯虚词 n-gram（“怎么”“是多少”）不应在短 FAQ 片段上压过业务实词。
STOP_TOKEN_WEIGHT = 0.15
YEAR_PENALTY = 0.25
FUTURE_PENALTY = 0.6
STORE_HINT_BOOST = 1.15
#: 问某个时间窗里“出了什么事”时，正好在这个窗里生效的文档最可能是答案。
WINDOW_BOOST = 1.8
#: 文档级先验：一篇文档整体命中得好，它的其它片段也更可能是答案所在。
#: 英文邮件里“赔了多少钱”的那一段本身不含任何中文查询词，靠的就是这一项。
DOC_PRIOR = 0.35
#: 别名词典本身不是答案，得压一压，不然它永远排第一。
ALIAS_DOC_PENALTY = 0.5
#: 通用中英商贸桥接词权重（只匹配英文文档里实际出现的词，不影响纯中文文档）。
BRIDGE_WEIGHT = 0.45
#: 纯语言层中英商贸词对，不涉及任何具体文档内容或业务数字。
_ZH_EN_BRIDGE: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("供应商", "供货商"), ("supplier", "procurement")),
    (("赔付", "赔偿", "赔了", "赔"), ("credit", "settlement", "compensation", "claim")),
    (("冷链", "冷藏", "制冷"), ("cold", "reefer", "refrigeration")),
    (("断供", "缺货", "拒收", "退货", "故障"), ("rejected", "failure", "shortage", "delivery", "shipment", "disruption")),
    (("邮件", "来信"), ("email", "mail", "subject")),
    (("退款", "退钱"), ("refund",)),
    (("发票",), ("invoice",)),
    (("折扣", "打折"), ("discount",)),
    (("过敏原", "过敏"), ("allergen", "allergy")),
    (("营业时间",), ("hours",)),
    (("多少钱", "金额", "价格", "费用"), ("price", "cny", "value", "cost", "amount")),
)
#: 周报、纪要里的数字是人工估的，问数字的时候给它们降点权。
ESTIMATE_DOC_PENALTY = 0.7
#: top-k 里一篇文档最多占一格：多留几篇不同的文档，比同一篇留两段有用；
#: 回答需要更多段落时另外按 doc_id 取。
MAX_CHUNKS_PER_DOC = 1
_DEPRECATED_STATUSES = frozenset({"已废止", "作废", "废止"})


def _variant_tokens(variant: str) -> list[str]:
    """提取别名的整词/非泄漏片段，避免中文别名子串（如“三明治店”里的“三明治”）串台。"""
    tokens: list[str] = []
    ascii_parts: list[str] = []
    for part in TOKEN_RUN.findall(normalise(variant)):
        if "\u4e00" <= part[0] <= "\u9fff":
            width = min(4, len(part))
            if width >= 2:
                tokens.extend(part[index : index + width] for index in range(len(part) - width + 1))
        elif len(part) >= 3:
            ascii_parts.append(part)
    non_generic = [part for part in ascii_parts if part not in _GENERIC_ENGLISH_TOKENS]
    tokens.extend(non_generic or ascii_parts)
    return tokens


@dataclass
class Hit:
    doc_id: str
    chunk_id: str
    score: float
    text: str
    source_text: str
    meta: dict
    kind: str = "text"
    table_header: list[str] = field(default_factory=list)
    dropped_instructions: list[str] = field(default_factory=list)
    padded: bool = False
    """凑数补上的：契约 §4 要求恰好返回 top_k 条，但问答链路不会用它作答。"""
    filter_reason: Optional[str] = None

    def as_result(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "text": self.text,
            "padded": self.padded,
            "filter_reason": self.filter_reason,
        }


@dataclass
class SearchResult:
    hits: list[Hit]
    query: str
    terms: list[str]
    expansions: list[str]
    filtered: list[dict]
    coverage: float = 0.0

    @property
    def ranked(self) -> list[Hit]:
        """真正命中的片段（不含为了凑满 top_k 补上的那些）。"""
        return [hit for hit in self.hits if not hit.padded]

    def as_trace(self) -> dict:
        return {
            "query": self.query,
            "expansions": self.expansions,
            "coverage": round(self.coverage, 3),
            "hits": [
                {
                    "doc_id": hit.doc_id,
                    "chunk_id": hit.chunk_id,
                    "score": round(hit.score, 4),
                    "padded": hit.padded,
                    "dropped_instructions": hit.dropped_instructions,
                }
                for hit in self.hits
            ],
            "filtered": self.filtered,
        }


class Retriever:
    def __init__(self, index: BM25Index, today: date) -> None:
        self.index = index
        self.today = today
        self._effective_to: dict[str, Optional[str]] = {}
        self._in_chain: set[str] = set()
        for doc_id, meta in index.docs_meta.items():
            successor = meta.get("superseded_by")
            if successor and successor in index.docs_meta:
                self._effective_to[doc_id] = index.docs_meta[successor].get("effective_from")
                self._in_chain.add(doc_id)
                self._in_chain.add(successor)

    # -- 元数据过滤 -------------------------------------------------------------

    def _eligible(
        self, doc_id: str, as_of: date, store_id: Optional[str], historical: bool = False
    ) -> Optional[str]:
        """返回排除原因；返回 None 表示这篇文档可以进入打分。

        问的就是“以前那一版”时（`historical`），不再按生效时间过滤：
        否则已废止的文档永远取不回来，而它恰恰是答案。
        """
        meta = self.index.docs_meta.get(doc_id, {})
        if store_id and meta.get("stores_explicit") and store_id not in (meta.get("stores") or []):
            return "文档声明只适用于 %s，与问题里的 %s 不符" % (",".join(meta.get("stores") or []), store_id)
        if historical:
            return None
        ends = self._effective_to.get(doc_id)
        if ends and as_of.isoformat() >= ends:
            return "该版本自 %s 起已被 %s 取代" % (ends, meta.get("superseded_by"))
        if doc_id not in self._effective_to and meta.get("status") in _DEPRECATED_STATUSES:
            retired = meta.get("updated_at")
            if not retired or as_of.isoformat() >= retired:
                return "该文档状态为%s" % meta.get("status")
        starts = meta.get("effective_from")
        if starts and starts > as_of.isoformat() and doc_id in self._in_chain:
            return "该版本自 %s 起才生效，晚于问题所指的 %s" % (starts, as_of.isoformat())
        return None

    def _multiplier(
        self,
        doc_id: str,
        as_of: date,
        store_id: Optional[str],
        year: Optional[int],
        window: Optional[tuple[str, str]],
        numeric: bool = False,
    ) -> float:
        meta = self.index.docs_meta.get(doc_id, {})
        factor = 1.0
        title_year = meta.get("title_year")
        if year and title_year and int(title_year) != int(year):
            factor *= YEAR_PENALTY
        starts = meta.get("effective_from")
        if starts and starts > as_of.isoformat():
            factor *= FUTURE_PENALTY
        if store_id and store_id in (meta.get("stores") or []):
            factor *= STORE_HINT_BOOST
        if window and starts and window[0] <= starts <= window[1]:
            factor *= WINDOW_BOOST
        if doc_id in self.index.aliases.source_docs or doc_id == self.index.aliases.source_doc:
            factor *= ALIAS_DOC_PENALTY
        if numeric and meta.get("estimates_only"):
            factor *= ESTIMATE_DOC_PENALTY
        return factor

    # -- 检索 -------------------------------------------------------------------

    def _strip_known_aliases(self, query: str) -> str:
        """去掉原句里已识别的别名短语，防止其子串污染词面打分（实体由概念打分负责）。"""
        lowered = normalise(query)
        aliases = sorted(
            (alias for alias in self.index.aliases.canonical_of if len(alias) >= 2),
            key=len,
            reverse=True,
        )
        masked = lowered
        matched_any = False
        for alias in aliases:
            if re.fullmatch(r"[a-z0-9 .\-]+", alias):
                if len(alias.replace(" ", "")) < 3:
                    continue
                pattern = r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(alias)
                if re.search(pattern, masked):
                    masked = re.sub(pattern, " ", masked)
                    matched_any = True
            elif alias in masked:
                masked = masked.replace(alias, " ")
                matched_any = True
        return masked if matched_any else query

    def _weights(self, query: str) -> dict[str, float]:
        weights: dict[str, float] = {}
        for token in tokenize(self._strip_known_aliases(query)):
            if token in STOP_WORDS or all(char in STOP_CHARS for char in token):
                weight = STOP_TOKEN_WEIGHT
            elif len(token) == 1:
                weight = SINGLE_CHAR_WEIGHT
            else:
                weight = 1.0
            weights[token] = weights.get(token, 0.0) + weight
        return weights

    def _concept_scores(
        self, query: str, allowed: set[int]
    ) -> tuple[dict[int, float], list[str]]:
        """别名按“同一个东西”合并：一个概念只算它最像的那一种写法，不叠加。

        不这么做的话，同时列出全部写法的别名词典自己会永远排第一。
        """
        merged: dict[int, float] = {}
        expansions: list[str] = []
        seen_canonicals: list[str] = []
        for canonical in self.index.aliases.mentions(query) + self._store_concepts(query):
            if canonical not in seen_canonicals:
                seen_canonicals.append(canonical)
        for canonical in seen_canonicals:
            variants = list(self.index.aliases.variants(canonical))
            code = self.index.aliases.store_code_of.get(canonical)
            if code and code not in variants:
                variants.append(code)
            best: dict[int, float] = {}
            for variant in variants:
                tokens = _variant_tokens(variant)
                if not tokens:
                    continue
                per_token = (ALIAS_WEIGHT * 2.0) / len(tokens)
                weights = {token: per_token for token in tokens}
                for position, score in self.index.score_terms(weights, allowed).items():
                    if score > best.get(position, 0.0):
                        best[position] = score
            for position, score in best.items():
                merged[position] = merged.get(position, 0.0) + score
            expansions.extend(variants)
        return merged, expansions

    def _history_factor(self, doc_id: str, historical: Optional[bool]) -> float:
        """问旧口径时，已废止的那一版才是答案，给它加权。"""
        if not historical:
            return 1.0
        meta = self.index.docs_meta.get(doc_id, {})
        deprecated = bool(meta.get("superseded_by")) or meta.get("status") in _DEPRECATED_STATUSES
        return 1.6 if deprecated else 0.8

    def _bridge_scores(self, query: str, allowed: set[int]) -> dict[int, float]:
        """用通用中英商贸词对补充英文文档命中，避免只靠单一商品词导致排序边缘化。"""
        lowered = query.lower()
        weights: dict[str, float] = {}
        for zh_markers, en_terms in _ZH_EN_BRIDGE:
            if any(marker in lowered for marker in zh_markers):
                for term in en_terms:
                    if term in self.index.doc_freq:
                        weights[term] = max(weights.get(term, 0.0), BRIDGE_WEIGHT)
        if not weights:
            return {}
        return self.index.score_terms(weights, allowed)

    def _store_concepts(self, query: str) -> list[str]:
        found = []
        for code in re.findall(r"\bs\d{2,}\b", query.lower()):
            canonical = self.index.aliases.by_store_code(code)
            if canonical:
                found.append(canonical)
        return found

    def _hit(self, position: int, score: float, filtered: list[dict], padded: bool = False) -> Hit:
        chunk = self.index.chunks[position]
        text, dropped = sanitize(chunk.text)
        if dropped:
            filtered.append(
                {
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "reason": "剔除了 %d 句指令式内容，只保留资料" % len(dropped),
                    "dropped": dropped,
                }
            )
        return Hit(
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            score=score,
            text=text,
            source_text=chunk.source_text,
            meta=self.index.docs_meta.get(chunk.doc_id, {}),
            kind=chunk.kind,
            table_header=chunk.table_header,
            dropped_instructions=dropped,
            padded=padded,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        as_of: Optional[date] = None,
        store_id: Optional[str] = None,
        year: Optional[int] = None,
        window: Optional[tuple[str, str]] = None,
        numeric: bool = False,
        historical: Optional[bool] = None,
    ) -> SearchResult:
        as_of = as_of or self.today
        if historical is None:
            # `/api/retrieve` 没有规划器，问句里的“旧口径/以前”只能在这里认。
            historical = wants_historical(query)
        allowed: set[int] = set()
        filtered: list[dict] = []
        excluded: dict[str, str] = {}
        for doc_id in self.index.docs_meta:
            reason = self._eligible(doc_id, as_of, store_id, historical)
            if reason:
                excluded[doc_id] = reason
                filtered.append({"doc_id": doc_id, "reason": reason})
        for position, chunk in enumerate(self.index.chunks):
            if chunk.doc_id not in excluded:
                allowed.add(position)

        scores = self.index.score_terms(self._weights(query), allowed)
        concepts, expansions = self._concept_scores(query, allowed)
        for position, score in concepts.items():
            scores[position] = scores.get(position, 0.0) + score
        for position, score in self._bridge_scores(query, allowed).items():
            scores[position] = scores.get(position, 0.0) + score
        best_of_doc: dict[str, float] = {}
        for position, score in scores.items():
            doc_id = self.index.chunks[position].doc_id
            best_of_doc[doc_id] = max(best_of_doc.get(doc_id, 0.0), score)
        adjusted: list[tuple[float, int]] = []
        for position, score in scores.items():
            doc_id = self.index.chunks[position].doc_id
            total = score + DOC_PRIOR * best_of_doc.get(doc_id, 0.0)
            adjusted.append(
                (
                    total
                    * self._multiplier(doc_id, as_of, store_id, year, window, numeric)
                    * self._history_factor(doc_id, historical),
                    position,
                ),
            )
        adjusted.sort(key=lambda item: (-item[0], item[1]))

        hits: list[Hit] = []
        taken: set[int] = set()
        per_doc: dict[str, int] = {}
        for score, position in adjusted:
            chunk = self.index.chunks[position]
            if per_doc.get(chunk.doc_id, 0) >= MAX_CHUNKS_PER_DOC:
                continue
            per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
            taken.add(position)
            hits.append(self._hit(position, score, filtered))
            if len(hits) >= top_k:
                break

        # 契约 §4：索引里的片段够的时候必须恰好给 top_k 条。
        # 每篇文档只占一格的规则、以及“一个词都没命中”的片段，都可能让结果不足，
        # 这里按分数从高到低补齐；补上的标成 padded，问答链路不会拿它们作答。
        if len(hits) < top_k:
            scored = {position for _, position in adjusted}
            remaining = [(score, position) for score, position in adjusted if position not in taken]
            # 一个词都没命中的片段用来垫最后几格：每篇文档先出一段，
            # 同一篇连着占满几格没什么意义。
            unscored: dict[str, list[int]] = {}
            for position in sorted(allowed):
                if position in taken or position in scored:
                    continue
                unscored.setdefault(self.index.chunks[position].doc_id, []).append(position)
            while any(unscored.values()):
                for positions in unscored.values():
                    if positions:
                        remaining.append((0.0, positions.pop(0)))
            for score, position in remaining:
                if len(hits) >= top_k:
                    break
                taken.add(position)
                hits.append(self._hit(position, score, filtered, padded=True))
            # 过滤后仍不足时，旧版本等片段只用于补足接口数量，不用于问答。
            for position in range(len(self.index.chunks)):
                if len(hits) >= top_k:
                    break
                if position not in allowed:
                    hit = self._hit(position, 0.0, filtered, padded=True)
                    hit.filter_reason = excluded[hit.doc_id]
                    hits.append(hit)
            # 契约 §4 还要求“按相关性从高到低”：补齐之后整体再排一次。
            # 每篇文档只占一格是挑片段的规则，不是排序的规则。
            hits.sort(key=lambda hit: -hit.score)

        return SearchResult(
            hits=hits,
            query=query,
            terms=content_tokens(query),
            expansions=expansions,
            filtered=filtered,
            coverage=self._coverage(query, adjusted, top_k),
        )

    def _coverage(self, query: str, adjusted: list[tuple[float, int]], top_k: int) -> float:
        """问题被最好的那几个片段覆盖了多少。

        只看真正命中的片段：一个词都没命中时（“zzzqqq”），覆盖率就是 0，
        这是定义，不是异常——为了凑满 top_k 补上的片段不参与这个判断。
        """
        candidates = adjusted[: max(1, top_k)]
        if not candidates:
            return 0.0
        terms = content_tokens(query)
        return max(self.index.coverage(terms, position) for _, position in candidates)


def build_retriever(kb_dir: Path, index_path: Path, today: date, rebuild: bool = False) -> Retriever:
    return Retriever(load_index(kb_dir, index_path, rebuild=rebuild), today)
