"""对接手时发现的清洗、指标和检索问题做回归检查。"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import sqlite3

import pytest

from kbqa.cleaning import clean_rows
from kbqa.index import build_index, load_index
from kbqa.loader import load_document, load_knowledge_base
from kbqa.retriever import Retriever
from kbqa.service import Service
from kbqa.timeparse import single_query_day
from kbqa.tools import DataTools


def _sale(order, day, product, qty, amount):
    return {
        "order_id": order,
        "date": day,
        "store_id": "S01",
        "product_id": product,
        "qty": str(qty),
        "amount": str(amount),
        "payment": "cash",
    }


def _write_doc(kb: Path, name: str, text: str) -> None:
    (kb / name).write_text(text, encoding="utf-8")


def test_cleaning_keeps_multi_product_orders_and_refunds():
    first = _sale("A1", "2026-06-01", "P01", 1, "10.00")
    rows = [
        first,
        dict(first),
        _sale("A1", "2026-06-01", "P02", 2, "5.00"),
        _sale("A1", "2026-06-02", "P01", 1, "-3.00"),
    ]

    kept, report = clean_rows(rows, {"S01"}, {"P01", "P02"})

    assert len(kept) == 3
    assert report.removed["6_duplicate_row"] == 1
    assert report.kept_refund_rows == 1


def test_zero_amount_is_kept_without_counting_as_a_sale_or_refund():
    rows = [_sale("Z1", "2026-06-02", "P01", 1, "0.00")]
    kept, report = clean_rows(rows, {"S01"}, {"P01"})

    assert len(kept) == report.kept_rows == 1
    assert (report.kept_sales_rows, report.kept_refund_rows) == (0, 0)


def test_cleaning_rejects_fractional_quantity():
    rows = [
        _sale("whole", "2026-06-01", "P01", "2.0", "18.00"),
        _sale("fractional", "2026-06-01", "P01", "1.5", "28.00"),
    ]

    kept, report = clean_rows(rows, {"S01"}, {"P01"})

    assert [(row[0], row[4]) for row in kept] == [("whole", 2)]
    assert report.removed["3_qty_le_zero"] == 1


def test_cleaning_strips_only_the_currency_prefix_and_outer_whitespace():
    rows = [
        _sale("sale", "2026-06-01", "P01", 1, "  ¥ 18.00  "),
        _sale("refund", "2026-06-01", "P01", 1, "￥-4.00"),
        _sale("inner-space", "2026-06-01", "P01", 1, "1 5.00"),
        _sale("inner-symbol", "2026-06-01", "P01", 1, "1¥5.00"),
    ]

    kept, report = clean_rows(rows, {"S01"}, {"P01"})

    assert [(row[0], row[5]) for row in kept] == [("sale", 1800), ("refund", -400)]
    assert report.note_unparseable_amount == 2


def test_receipt_lines_compare_exact_amounts_before_rounding():
    rows = [
        _sale("A", "2026-06-01", "P01", 1, "1.003"),
        _sale("A", "2026-06-01", "P01", 1, " ¥1.0030 "),
        _sale("A", "2026-06-01", "P01", 1, "1.004"),
        _sale("A", "2026-06-01", "P01", 2, "2.00"),
    ]

    kept, report = clean_rows(rows, {"S01"}, {"P01"})

    assert report.removed["6_duplicate_row"] == 1
    assert [(row[4], row[5]) for row in kept] == [(1, 100), (1, 100), (2, 200)]


def test_sales_and_refunds_round_half_cents_per_line():
    amounts = ["1.005", "1.005", "-1.005", "0.005", "-0.005", "0.004", "-0.004"]
    rows = [_sale(str(index), "2026-06-01", "P01", 1, amount) for index, amount in enumerate(amounts)]

    kept, report = clean_rows(rows, {"S01"}, {"P01"})

    assert [row[5] for row in kept] == [101, 101, -101, 1, -1, 0, 0]
    assert (report.kept_sales_rows, report.kept_refund_rows) == (3, 2)


@pytest.fixture
def metrics_db(tmp_path):
    db = tmp_path / "sales.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE sales_clean (order_id TEXT, date TEXT, store_id TEXT, "
            "product_id TEXT, qty INTEGER, amount_cents INTEGER, payment TEXT, is_refund INTEGER)"
        )
    return db


def test_summary_uses_distinct_orders_and_subtracts_refunds(metrics_db):
    with sqlite3.connect(metrics_db) as conn:
        conn.executemany(
            "INSERT INTO sales_clean VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("A1", "2026-06-01", "S01", "P01", 1, 1000, "cash", 0),
                ("A1", "2026-06-01", "S01", "P02", 2, 500, "cash", 0),
                ("A1", "2026-06-02", "S01", "P01", 1, -300, "cash", 1),
                ("Z1", "2026-06-02", "S01", "P01", 1, 0, "cash", 0),
            ],
        )
    tools = DataTools(metrics_db)

    result = tools.query_metrics("2026-06-01", "2026-06-02")
    days = tools.daily_metrics("2026-06-01", "2026-06-03")["days"]
    valid_rows = tools.valid_sales_rows()
    tools.close()

    assert valid_rows == 3
    assert (result["net_revenue"], result["refund_amount"]) == (12.0, 3.0)
    assert (result["orders"], result["aov"], result["qty"]) == (1, 12.0, 2)
    assert days == [
        {"date": "2026-06-01", "net_revenue": 15.0, "orders": 1, "aov": 15.0},
        {"date": "2026-06-02", "net_revenue": -3.0, "orders": 0, "aov": None},
        {"date": "2026-06-03", "net_revenue": 0.0, "orders": 0, "aov": None},
    ]


def test_order_counts_use_known_ids_across_stores_and_keep_unidentified_sales(metrics_db):
    day, next_day = "2026-06-01", "2026-06-02"
    rows = [
        _sale("001", day, "P01", 1, "2.10"),
        dict(_sale("001", day, "P01", 1, "3.00"), store_id="S02"),
        _sale("   ", day, "P01", 1, "4.20"),
        _sale(None, next_day, "P01", 2, "5.00"),
        _sale("", next_day, "P01", 1, "-1.00"),
    ]
    kept, _ = clean_rows(rows, {"S01", "S02"}, {"P01"})
    with sqlite3.connect(metrics_db) as conn:
        conn.executemany("INSERT INTO sales_clean VALUES (?, ?, ?, ?, ?, ?, ?, ?)", kept)
    tools = DataTools(metrics_db)
    combined = tools.query_metrics(day, day)
    stores = [tools.query_metrics(day, day, store)["orders"] for store in ("S01", "S02")]
    missing = tools.query_metrics(next_day, next_day)
    days = tools.daily_metrics(day, next_day)["days"]
    valid_rows = tools.valid_sales_rows()
    tools.close()

    assert (combined["net_revenue"], combined["orders"], combined["aov"]) == (9.3, 1, 9.3)
    assert stores == [1, 1]
    assert (missing["net_revenue"], missing["refund_amount"], missing["qty"]) == (4.0, 1.0, 1)
    assert (missing["orders"], missing["aov"]) == (0, None)
    assert [(entry["orders"], entry["aov"]) for entry in days] == [(1, 9.3), (0, None)]
    assert valid_rows == 5


def test_loads_markdown_txt_and_html_documents(tmp_path):
    _write_doc(tmp_path, "KB-901_note.md", "# 手册\n内容甲")
    (tmp_path / "KB-902_note.txt").write_bytes("旧系统导出的内容乙".encode("gbk"))
    _write_doc(tmp_path, "KB-903_note.html", "<html><body><p>页面内容丙</p></body></html>")

    documents, _ = load_knowledge_base(tmp_path)

    assert {doc.doc_id for doc in documents} == {"KB-901", "KB-902", "KB-903"}
    assert "旧系统导出的内容乙" in next(doc.text for doc in documents if doc.doc_id == "KB-902")
    assert "页面内容丙" in next(doc.text for doc in documents if doc.doc_id == "KB-903")


def test_index_uses_only_filename_document_ids(tmp_path):
    _write_doc(tmp_path, "KB-901_policy.md", "---\ndoc_id: KB-991\n---\n# 配送规则\n正文")
    _write_doc(tmp_path, "README.md", "---\ndoc_id: KB-992\n---\n# 目录说明")

    index = build_index(tmp_path)

    assert set(index.docs_meta) == {"KB-901"}
    assert {chunk.doc_id for chunk in index.chunks} == {"KB-901"}


def test_index_keeps_earlier_and_later_document_chunks(tmp_path):
    _write_doc(tmp_path, "KB-901_note.md", "# 第一节\n前面的内容\n\n## 第二节\n后面的内容")

    index = build_index(tmp_path)
    chunks = [chunk.text for chunk in index.chunks if chunk.doc_id == "KB-901"]

    assert any("前面的内容" in chunk for chunk in chunks)
    assert any("后面的内容" in chunk for chunk in chunks)


def test_search_matches_chinese_query_without_spaces(tmp_path):
    _write_doc(tmp_path, "KB-901_note.md", "# 售后\n饮品订单出现问题后可在两天内申请售后。")
    index = build_index(tmp_path)

    result = Retriever(index, date(2026, 9, 1)).search("饮品订单售后怎么申请", top_k=1)

    assert result.hits[0].doc_id == "KB-901"
    assert result.hits[0].score > 0
    assert not result.hits[0].padded


def test_specific_chinese_phrase_outranks_generic_refund(tmp_path):
    _write_doc(tmp_path, "KB-901_rule.md", "# 点心售后\n蓝莓甜点订单收到后两天内受理。")
    _write_doc(tmp_path, "KB-902_other.md", "# 余额退回\n未消费余额可以申请退回。申请退款需在规定时间内提出。")
    index = build_index(tmp_path)

    result = Retriever(index, date(2026, 9, 1)).search("蓝莓甜点订单多久内可以申请退款", top_k=2)

    assert result.hits[0].doc_id == "KB-901"


def test_index_cache_detects_changed_added_and_removed_documents(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    first = kb / "KB-901_note.md"
    first.write_text("# 条款\n修改前", encoding="utf-8")
    cache = tmp_path / "cache.json"
    original = load_index(kb, cache)

    first.write_text("# 条款\n修改后", encoding="utf-8")
    _write_doc(kb, "KB-902_note.md", "# 新条款\n新增内容")
    updated = load_index(kb, cache)

    assert updated.key != original.key
    assert "修改后" in updated.texts["KB-901"]
    assert "KB-902" in updated.docs_meta

    first.unlink()
    removed = load_index(kb, cache)
    assert "KB-901" not in removed.docs_meta


def test_health_counts_documents_in_index_not_files_on_disk(tmp_path):
    _write_doc(tmp_path, "KB-901_note.md", "# 手册\n正文")
    _write_doc(tmp_path, "README.md", "这是目录说明")
    index = build_index(tmp_path)
    service = Service.__new__(Service)
    service.index = index
    service.settings = SimpleNamespace(kb_dir=tmp_path, llm_mode="mock", today=date(2026, 9, 1))
    service.tools = SimpleNamespace(cleaning_report=lambda: {}, valid_sales_rows=lambda: 0)
    service.data_period = {"start": None, "end": None}

    assert service.health()["kb_docs"] == 1


@pytest.fixture
def policy_service(tmp_path):
    _write_doc(
        tmp_path,
        "KB-901_old.md",
        "---\ndoc_id: KB-901\neffective_from: 2025-01-01\nsuperseded_by: KB-902\n---\n# 旧规则\n旧规则正文",
    )
    _write_doc(
        tmp_path,
        "KB-902_new.md",
        "---\ndoc_id: KB-902\neffective_from: 2026-01-01\n---\n# 新规则\n新规则正文",
    )
    service = Service.__new__(Service)
    service.settings = SimpleNamespace(today=date(2026, 9, 1))
    service.index = build_index(tmp_path)
    service.retriever = Retriever(service.index, service.settings.today)
    return service


def test_retrieve_fills_top_k_even_if_old_documents_are_filtered(policy_service):
    results = policy_service.retrieve("规则", top_k=2)["results"]

    assert [hit["doc_id"] for hit in results] == ["KB-902", "KB-901"]
    assert [hit["padded"] for hit in results] == [False, True]
    assert results[0].get("filter_reason") is None
    assert "KB-902" in results[1]["filter_reason"]


@pytest.mark.parametrize(("query", "expected"), [
    ("2025年12月31日执行哪份规则？", "KB-901"),
    ("2026-01-01 当时的规定是什么？", "KB-902"),
    ("旧版规则是什么？", "KB-901"),
    ("现行规则是什么？", "KB-902"),
])
def test_retrieve_uses_policy_effective_on_the_requested_date(policy_service, query, expected):
    first = policy_service.retrieve(query, top_k=1)["results"][0]

    assert first["doc_id"] == expected
    assert not first["padded"]


@pytest.mark.parametrize(("query", "expected"), [
    ("2026年5月15日和6月15日的政策有什么变化？", None),
    ("2026年5月15日和16日的政策有什么变化？", None),
    ("2026年2月30日执行哪份政策？", None),
    ("五月十五日购买后七日内可以退吗？", date(2026, 5, 15)),
])
def test_policy_date_requires_one_valid_calendar_day(query, expected):
    assert single_query_day(query, date(2026, 9, 1)) == expected


def test_api_fixture_does_not_replace_other_retrievers(client, tmp_path):
    _write_doc(tmp_path, "KB-901_note.md", "# Demo\nalpha beta")
    index = build_index(tmp_path)

    result = Retriever(index, date(2026, 9, 1)).search("alpha", top_k=1)

    assert result.hits[0].doc_id == "KB-901"


def test_cleaning_accepts_numeric_fields_and_leading_sign_currency():
    rows = [
        {**_sale("num", "2026-06-01", "P01", 1, 18.5), "qty": 1, "amount": 18.5},
        {**_sale("zero-float", "2026-06-01", "P01", 2, 0.0), "qty": 2, "amount": 0.0},
        _sale("lead-sign", "2026-06-01", "P01", "1", "-¥38.00"),
        _sale("lead-space", "2026-06-01", "P01", "1", "- ¥ 4.50"),
        _sale("double-sign", "2026-06-01", "P01", "1", "-¥-38.00"),
        {**_sale("whole-float", "2026-06-01", "P01", 1.0, "12.00"), "qty": 1.0},
        {**_sale("frac-float", "2026-06-01", "P01", 1.5, "12.00"), "qty": 1.5},
    ]

    kept, report = clean_rows(rows, {"S01"}, {"P01"})

    assert [(row[0], row[4], row[5]) for row in kept] == [
        ("num", 1, 1850),
        ("zero-float", 2, 0),
        ("lead-sign", 1, -3800),
        ("lead-space", 1, -450),
        ("whole-float", 1, 1200),
    ]
    assert report.kept_rows == 5
    assert (report.kept_sales_rows, report.kept_refund_rows) == (2, 2)
    assert report.note_unparseable_amount == 1


def test_metrics_rejects_compact_iso_date_without_hyphens(client):
    summary = client.get("/api/metrics/summary", params={"start": "20260601", "end": "20260630"})
    daily = client.get("/api/metrics/daily", params={"start": "20260601", "end": "20260630"})

    assert summary.status_code == 400
    assert daily.status_code == 400


def test_loader_handles_utf8_bom_htm_yaml_stores_and_oa_titles(tmp_path):
    (tmp_path / "KB-901_bom.md").write_bytes(
        (
            "\ufeff---\n"
            "title: BOM 规则\n"
            "status: 已废止\n"
            "superseded_by: KB-902\n"
            "effective_from: 2026-01-01\n"
            "stores: S01\n"
            "---\n"
            "# 正文\n规则"
        ).encode("utf-8")
    )
    _write_doc(
        tmp_path,
        "KB-902_multiline.md",
        "---\ntitle: 多行门店\nstores:\n  - S01\n  - S02\n---\n# 正文\n多行列表",
    )
    _write_doc(
        tmp_path,
        "KB-903_faq.htm",
        "<html><body><h1>常见问题</h1><p>" + ("前置说明。" * 80) + "</p>"
        "<h2>怎么退卡？</h2><p>请携带小票到门店前台办理退卡。</p></body></html>",
    )
    _write_doc(
        tmp_path,
        "KB-904_oa.txt",
        "====================================\n"
        "合味餐饮管理（上海）有限公司 OA 公文系统 导出文件\n"
        "导出时间：2026-08-12\n\n"
        "标题：关于门店延长营业的通知\n\n"
        "正文内容。\n",
    )

    bom_doc = load_document(tmp_path / "KB-901_bom.md")
    ml_doc = load_document(tmp_path / "KB-902_multiline.md")
    oa_doc = load_document(tmp_path / "KB-904_oa.txt")
    index = build_index(tmp_path)

    assert bom_doc is not None
    assert (bom_doc.title, bom_doc.status, bom_doc.superseded_by) == ("BOM 规则", "已废止", "KB-902")
    assert bom_doc.effective_from == date(2026, 1, 1)
    assert bom_doc.stores == ["S01"]
    assert bom_doc.stores_explicit is True

    assert ml_doc is not None
    assert ml_doc.stores == ["S01", "S02"]
    assert ml_doc.stores_explicit is True

    assert oa_doc is not None
    assert oa_doc.title == "关于门店延长营业的通知"

    assert "KB-903" in index.docs_meta
    assert any(
        chunk.heading.endswith("怎么退卡？") and chunk.source_text.startswith("怎么退卡？")
        for chunk in index.chunks_of("KB-903")
    )


def test_alias_table_uses_canonical_column_and_avoids_generic_english_poisoning(tmp_path):
    _write_doc(
        tmp_path,
        "KB-901_aliases.md",
        "# 别名词典\n\n"
        "| 门店编号 | 数据库写法 | 常见别名 |\n"
        "|---|---|---|\n"
        "| S01 | Super Souper | SS、汤面店 |\n\n"
        "| 数据库写法 | 常见别名 |\n"
        "|---|---|\n"
        "| 冷萃乌龙茶 | Cold Brew Oolong |\n"
        "| 三文鱼poke | Salmon Poke |\n",
    )
    _write_doc(
        tmp_path,
        "KB-902_email.txt",
        "Subject: Cold Chain Delivery Failure\n\n"
        "The cold chain reefer truck broke down. All salmon pallets were rejected. "
        "We will issue a credit note of CNY 8,600 for the settlement.\n",
    )
    _write_doc(
        tmp_path,
        "KB-903_tea.md",
        "# 新品上市\n冷萃乌龙茶首月目标销量 5000 杯。\n",
    )

    index = build_index(tmp_path)
    retriever = Retriever(index, date(2026, 9, 1))

    assert index.aliases.store_code_of.get("Super Souper") == "S01"
    assert index.aliases.resolve("汤面店") == "Super Souper"
    assert "冷萃乌龙茶" not in index.aliases.strict_mentions("Tasman Cold Chain Seafood")

    tea_hits = retriever.search("冷萃乌龙茶目标销量", top_k=3).hits
    assert tea_hits[0].doc_id == "KB-903"

    incident_hits = retriever.search("冷链车坏了供应商怎么赔", top_k=2).hits
    assert any(hit.doc_id == "KB-902" and not hit.padded for hit in incident_hits)


def test_retrieve_uses_month_and_before_date_for_policy_selection(tmp_path):
    _write_doc(
        tmp_path,
        "KB-901_refund_v1.md",
        "---\ntitle: 退款政策 v1\neffective_from: 2025-10-01\nsuperseded_by: KB-902\n---\n"
        "# 退款政策 v1\n外卖订单购买后 7 天内可申请退款。",
    )
    _write_doc(
        tmp_path,
        "KB-902_refund_v2.md",
        "---\ntitle: 退款政策 v2\neffective_from: 2026-06-15\n---\n"
        "# 退款政策 v2\n外卖订单送达后 24 小时内可申请退款。",
    )
    service = Service.__new__(Service)
    service.settings = SimpleNamespace(today=date(2026, 9, 1))
    service.index = build_index(tmp_path)
    service.retriever = Retriever(service.index, service.settings.today)

    cases = [
        ("2026年5月外卖多久能退", "KB-901"),
        ("5月外卖多久能退", "KB-901"),
        ("6月15日之前的旧版外卖退款规则", "KB-901"),
        ("6月15日前的外卖退款规则", "KB-901"),
        ("2026年6月15日当时的外卖退款规则", "KB-902"),
    ]
    for query, expected in cases:
        top = service.retrieve(query, top_k=1)["results"][0]
        assert top["doc_id"] == expected, query
        assert not top["padded"], query


def test_retrieve_prefers_current_year_and_excludes_deprecated_without_successor(tmp_path):
    _write_doc(
        tmp_path,
        "KB-903_2025_promo.md",
        "---\ntitle: 2025 年 618 活动方案\nstatus: 归档\neffective_from: 2025-06-18\n---\n"
        "# 2025 年 618 活动方案\n618 活动方案全部门店参与，特价 ¥25，目标销量 300 份。",
    )
    _write_doc(
        tmp_path,
        "KB-904_2026_promo.md",
        "---\ntitle: 2026 年 618 活动方案\nstatus: 现行\neffective_from: 2026-06-18\n---\n"
        "# 2026 年 618 活动方案\n今年 618 活动方案仅限 S02，活动价 ¥29。",
    )
    _write_doc(
        tmp_path,
        "KB-905_old_rule.md",
        "---\ntitle: 门禁旧规则\nstatus: 已废止\neffective_from: 2025-01-01\nupdated_at: 2026-03-01\n---\n"
        "# 门禁旧规则\n门禁卡遗失需登记。",
    )
    _write_doc(
        tmp_path,
        "KB-906_new_rule.md",
        "---\ntitle: 门禁现行规定\nstatus: 现行\neffective_from: 2026-03-01\n---\n"
        "# 门禁现行规定\n门禁刷脸通行。",
    )

    service = Service.__new__(Service)
    service.settings = SimpleNamespace(today=date(2026, 9, 1))
    service.index = build_index(tmp_path)
    service.retriever = Retriever(service.index, service.settings.today)

    assert service.retrieve("618 活动方案是什么", top_k=2)["results"][0]["doc_id"] == "KB-904"
    assert service.retrieve("去年 618 活动方案是什么", top_k=2)["results"][0]["doc_id"] == "KB-903"

    current_hits = service.retrieve("门禁卡怎么处理", top_k=4)["results"]
    assert current_hits[0]["doc_id"] == "KB-906"
    deprecated_hit = next(item for item in current_hits if item["doc_id"] == "KB-905")
    assert deprecated_hit["padded"] is True
    assert deprecated_hit["filter_reason"]

    old_hits = service.retrieve("旧版门禁规则是什么", top_k=2)["results"]
    assert old_hits[0]["doc_id"] == "KB-905"
    assert old_hits[0]["padded"] is False


def test_settings_isolates_index_path_for_custom_var_dir(monkeypatch, tmp_path):
    from kbqa.config import PROJECT_DIR, load_settings

    monkeypatch.delenv("VAR_DIR", raising=False)
    default_settings = load_settings()
    assert default_settings.index_path == PROJECT_DIR / ".cache" / "index.json"

    custom_var = tmp_path / "custom_var"
    monkeypatch.setenv("VAR_DIR", str(custom_var))
    custom_settings = load_settings()
    assert custom_settings.index_path == (custom_var / "index.json").resolve()


def test_end_to_end_swap_data_and_rules_rebuild(monkeypatch, tmp_path):
    from kbqa import config, rebuild

    data_dir = tmp_path / "data"
    kb_dir = tmp_path / "kb"
    var_dir = tmp_path / "var"
    data_dir.mkdir()
    kb_dir.mkdir()

    with sqlite3.connect(data_dir / "pos.db") as conn:
        conn.execute("CREATE TABLE stores (store_id TEXT PRIMARY KEY, store_name TEXT, category TEXT, district TEXT)")
        conn.execute(
            "CREATE TABLE products (product_id TEXT PRIMARY KEY, product_name TEXT, product_category TEXT, unit_price REAL)"
        )
        conn.execute(
            "CREATE TABLE sales (order_id TEXT, date TEXT, store_id TEXT, product_id TEXT, qty, amount, payment TEXT)"
        )
        conn.execute("INSERT INTO stores VALUES ('S01', 'Alpha Cafe', '饮品', '徐汇')")
        conn.execute("INSERT INTO products VALUES ('P01', '冷萃乌龙茶', '茶饮', 18.0)")
        conn.execute("INSERT INTO products VALUES ('P02', '三文鱼饭', '主食', 38.0)")
        conn.executemany(
            "INSERT INTO sales VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("O1", "2026-06-01", "s01 ", "P01", 1, 18.0, "微信"),
                ("O1", "2026/6/1", "S01", "P01", "1", "18.00", "微信"),  # 完全重复
                ("O1", "01-06-2026", "S01", "P02", 2, "¥38.00", "微信"),  # 同单不同商品
                ("O1", "2026-06-02", "S01", "P01", 1, "-¥6.00", "微信"),  # 次日退款
                ("O2", "2026-06-02", "S01", "P01", 1, 0.0, "现金"),  # 零元行
                ("O3", "2026-06-03", "S99", "P01", 1, 20.0, "现金"),  # 脏门店
            ],
        )

    (kb_dir / "README.md").write_text("# 说明文件，无 KB 编号", encoding="utf-8")
    (kb_dir / "KB-901_aliases.md").write_text(
        "# 别名词典\n\n"
        "| 门店编号 | 数据库写法 | 常见别名 |\n"
        "|---|---|---|\n"
        "| S01 | Alpha Cafe | 阿尔法店 |\n\n"
        "| 数据库写法 | 常见别名 |\n"
        "|---|---|\n"
        "| 冷萃乌龙茶 | Cold Brew Oolong |\n"
        "| 三文鱼饭 | Salmon Bowl |\n",
        encoding="utf-8",
    )
    (kb_dir / "KB-902_refund_v1.md").write_bytes(
        "\ufeff---\ntitle: 退款政策 v1\neffective_from: 2026-01-01\nsuperseded_by: KB-903\n---\n"
        "# 退款政策 v1\n5 月规则：7 天内凭小票退单。".encode("utf-8")
    )
    (kb_dir / "KB-903_refund_v2.md").write_text(
        "---\ntitle: 退款政策 v2\neffective_from: 2026-06-15\n---\n"
        "# 退款政策 v2\n6 月 15 日起：24 小时内自助退款。",
        encoding="utf-8",
    )
    (kb_dir / "KB-904_faq.htm").write_text(
        "<html><body><h1>FAQ</h1><h2>发票怎么开？</h2><p>小程序自助开票。</p></body></html>",
        encoding="utf-8",
    )
    (kb_dir / "KB-905_hours.txt").write_bytes(
        "OA 导出抬头\n\n标题：营业时间通知\n\n阿尔法店周五延长到 23:00。\n".encode("gb18030")
    )
    (kb_dir / "KB-906_old_badge.md").write_text(
        "---\ntitle: 旧工牌规范\nstatus: 已废止\neffective_from: 2025-01-01\nupdated_at: 2026-02-01\n---\n"
        "# 旧工牌规范\n工牌需佩戴在左胸。",
        encoding="utf-8",
    )
    (kb_dir / "KB-907_email.txt").write_text(
        "Subject: Cold Chain Delivery Failure\n\n"
        "Salmon shipment rejected due to cold chain failure. Credit note CNY 5,000 issued.\n",
        encoding="utf-8",
    )

    repo_cache = config.PROJECT_DIR / ".cache" / "index.json"
    before_bytes = repo_cache.read_bytes() if repo_cache.exists() else None

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("KB_DIR", str(kb_dir))
    monkeypatch.setenv("VAR_DIR", str(var_dir))
    assert rebuild.main() == 0

    if before_bytes is not None:
        assert repo_cache.read_bytes() == before_bytes
    assert (var_dir / "index.json").exists()

    service = Service(config.load_settings())
    health = service.health()
    assert health["kb_docs"] == 7
    assert health["valid_sales_rows"] == 3

    summary = service.metrics_summary("2026-06-01", "2026-06-03")
    assert (summary["net_revenue"], summary["refund_amount"], summary["orders"], summary["aov"], summary["qty"]) == (
        50.0, 6.0, 1, 50.0, 2
    )
    daily = service.metrics_daily("2026-06-01", "2026-06-03")["days"]
    assert daily == [
        {"date": "2026-06-01", "net_revenue": 56.0, "orders": 1, "aov": 56.0},
        {"date": "2026-06-02", "net_revenue": -6.0, "orders": 0, "aov": None},
        {"date": "2026-06-03", "net_revenue": 0.0, "orders": 0, "aov": None},
    ]

    assert service.retrieve("5月外卖怎么退款", top_k=3)["results"][0]["doc_id"] == "KB-902"
    assert service.retrieve("现在外卖怎么退款", top_k=3)["results"][0]["doc_id"] == "KB-903"
    assert service.retrieve("发票怎么开", top_k=3)["results"][0]["doc_id"] == "KB-904"
    assert service.retrieve("阿尔法店周五营业到几点", top_k=3)["results"][0]["doc_id"] == "KB-905"
    assert service.retrieve("冷链断供供应商赔了多少", top_k=3)["results"][0]["doc_id"] == "KB-907"


def test_store_alias_reaches_notice_that_only_declares_store_code(monkeypatch, tmp_path):
    """门店新别名里含有商品词，通知正文只写门店编号、文件头声明适用门店。"""
    import shutil

    from kbqa import config, rebuild

    kb_dir = tmp_path / "kb"
    shutil.copytree(config.PROJECT_DIR.parent / "knowledge_base", kb_dir)
    alias_doc = next(kb_dir.glob("handbook/KB-003_*.md"))
    text = alias_doc.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if "| S04 |" in line)
    alias_doc.write_text(text.replace(row, row.rstrip(" |") + "、三明治店 |"), encoding="utf-8")
    notice = (
        "---\ntitle: {code} 周末延长营业通知\ntype: 通知\nstatus: 现行\n"
        "effective_from: 2026-08-22\nstores: [{code}]\n---\n\n"
        "# {code} 周末延长营业通知\n\n自 2026-08-22 起，{code} 每周五、周六营业至 22:00，其余日期不变。\n"
    )
    _write_doc(kb_dir / "notices", "KB-990_门店周末延长营业通知.md", notice.format(code="S04"))
    _write_doc(kb_dir / "notices", "KB-991_其他门店周末延长营业通知.md", notice.format(code="S02"))

    monkeypatch.setenv("DATA_DIR", str(config.PROJECT_DIR.parent / "data"))
    monkeypatch.setenv("KB_DIR", str(kb_dir))
    monkeypatch.setenv("VAR_DIR", str(tmp_path / "var"))
    assert rebuild.main() == 0
    service = Service(config.load_settings())

    for query in ("三明治店周五开到几点", "阿里嘎多周五开到几点"):
        ranked = [hit["doc_id"] for hit in service.retrieve(query, top_k=5)["results"]]
        assert "KB-990" in ranked, (query, ranked)
        if "KB-991" in ranked:
            assert ranked.index("KB-990") < ranked.index("KB-991"), (query, ranked)


def test_frontmatter_only_store_notice_matches_alias_and_code(monkeypatch, tmp_path):
    """通知正文与标题完全不出现门店编号时，仅靠文件头 `stores` 仍能被别名、标准名和编号命中。"""
    import shutil

    from kbqa import config, rebuild

    kb_dir = tmp_path / "kb"
    shutil.copytree(config.PROJECT_DIR.parent / "knowledge_base", kb_dir)
    alias_doc = next(kb_dir.glob("handbook/KB-003_*.md"))
    text = alias_doc.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if "| S04 |" in line)
    alias_doc.write_text(text.replace(row, row.rstrip(" |") + "、三明治店 |"), encoding="utf-8")
    notice = (
        "---\ntitle: 周末延长营业通知\ntype: 通知\nstatus: 现行\n"
        "effective_from: 2026-08-22\nstores: [{code}]\n---\n\n"
        "# 周末延长营业通知\n\n自 2026-08-22 起，周五、周六营业至 22:00。\n"
    )
    _write_doc(kb_dir / "notices", "KB-992_周末延长营业通知.md", notice.format(code="S04"))
    _write_doc(kb_dir / "notices", "KB-993_周末延长营业通知.md", notice.format(code="S02"))

    monkeypatch.setenv("DATA_DIR", str(config.PROJECT_DIR.parent / "data"))
    monkeypatch.setenv("KB_DIR", str(kb_dir))
    monkeypatch.setenv("VAR_DIR", str(tmp_path / "var"))
    assert rebuild.main() == 0
    service = Service(config.load_settings())

    for query in (
        "三明治店周五开到几点",
        "阿里嘎多周五开到几点",
        "Arigato Sando周五开到几点",
        "S04周五开到几点",
    ):
        ranked = [hit["doc_id"] for hit in service.retrieve(query, top_k=5)["results"]]
        assert "KB-992" in ranked, (query, ranked)
        assert "KB-993" not in ranked or ranked.index("KB-992") < ranked.index("KB-993"), (query, ranked)
