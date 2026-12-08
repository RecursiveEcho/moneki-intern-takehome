"""对接手时发现的清洗、指标和检索问题做回归检查。"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import sqlite3

import pytest

from kbqa.cleaning import clean_rows
from kbqa.index import build_index, load_index
from kbqa.loader import load_knowledge_base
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
