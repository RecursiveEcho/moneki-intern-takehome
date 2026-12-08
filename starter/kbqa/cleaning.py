"""把原始 sales 导进 var/clean.db，指标都查这张表。"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, Optional

#: KB-001 §2.2 接受的三种日期格式。第三种是旧 POS 导出，**日在前**。
_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_SLASH = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")
_DAY_FIRST = re.compile(r"^(\d{1,2})-(\d{1,2})-(\d{4})$")

REMOVAL_REASONS = (
    "1_unparseable_date",
    "2_empty_amount",
    "3_qty_le_zero",
    "4_store_not_in_stores",
    "5_product_not_in_products",
    "6_duplicate_row",
)


def _as_text(value: object) -> str:
    """把标量字段安全转为去空白文本，避免数值型字段调用 strip 报错或 0 值被当空。"""
    return "" if value is None else str(value).strip()


def normalise_id(value: object) -> str:
    """KB-001 §2.1：去首尾空白并转大写。`s01`、`S01 `、` p06` 都是可恢复的写法。"""
    return _as_text(value).upper()


def parse_date(value: object) -> Optional[date]:
    """KB-001 §2.2：三种格式，`DD-MM-YYYY` 日在前。解析不了的返回 None。"""
    text = _as_text(value)
    if not text:
        return None
    for pattern, order in ((_ISO, "ymd"), (_SLASH, "ymd"), (_DAY_FIRST, "dmy")):
        match = pattern.match(text)
        if not match:
            continue
        a, b, c = (int(part) for part in match.groups())
        year, month, day = (a, b, c) if order == "ymd" else (c, b, a)
        try:
            return date(year, month, day)
        except ValueError:
            return None
    return None


def parse_amount(value: object) -> tuple[Optional[Decimal], str]:
    """按元解析实收金额，保留原始精度供七字段判重。"""
    text = _as_text(value)
    if text.startswith(("+", "-")):
        sign, rest = text[0], text[1:].lstrip()
        if rest.startswith(("¥", "￥")):
            text = sign + rest[1:].lstrip()
    elif text.startswith(("¥", "￥")):
        text = text[1:].lstrip()
    if not text:
        return None, "empty"
    try:
        amount = Decimal(text)
    except InvalidOperation:
        return None, "bad"
    if not amount.is_finite():
        return None, "bad"
    return amount, "ok"


def parse_qty(value: object) -> Optional[int]:
    """KB-001 §2.4：按整数解析。解析不了的按 0 处理，会被 §3.3 剔除。"""
    text = _as_text(value)
    if not text:
        return None
    try:
        number = Decimal(text)
        qty = int(number)
    except (InvalidOperation, ValueError, OverflowError):
        return None
    return qty if number == qty else None


@dataclass
class CleaningReport:
    raw_rows: int = 0
    kept_rows: int = 0
    kept_sales_rows: int = 0
    kept_refund_rows: int = 0
    removed: dict[str, int] = field(default_factory=lambda: {k: 0 for k in REMOVAL_REASONS})
    note_unparseable_amount: int = 0

    def as_dict(self) -> dict:
        return {
            "raw_rows": self.raw_rows,
            "removed": dict(self.removed, note_unparseable_amount=self.note_unparseable_amount),
            "kept_rows": self.kept_rows,
            "kept_sales_rows": self.kept_sales_rows,
            "kept_refund_rows": self.kept_refund_rows,
        }


def open_readonly(path: Path) -> sqlite3.Connection:
    """只读连接。"""
    conn = sqlite3.connect("file:%s?mode=ro" % path.as_posix(), uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def clean_rows(
    rows: Iterable[sqlite3.Row],
    store_ids: set[str],
    product_ids: set[str],
) -> tuple[list[tuple], CleaningReport]:
    """KB-001 §3：按顺序剔除，最后按七个规范化字段去重。"""
    report = CleaningReport()
    seen: set[tuple] = set()
    kept: list[tuple] = []
    for row in rows:
        report.raw_rows += 1
        day = parse_date(row["date"])
        if day is None:
            report.removed["1_unparseable_date"] += 1
            continue
        amount, status = parse_amount(row["amount"])
        if amount is None:
            report.removed["2_empty_amount"] += 1
            if status == "bad":
                report.note_unparseable_amount += 1
            continue
        qty = parse_qty(row["qty"])
        if qty is None or qty <= 0:
            report.removed["3_qty_le_zero"] += 1
            continue
        store_id = normalise_id(row["store_id"])
        if store_id not in store_ids:
            report.removed["4_store_not_in_stores"] += 1
            continue
        product_id = normalise_id(row["product_id"])
        if product_id not in product_ids:
            report.removed["5_product_not_in_products"] += 1
            continue
        order_id = _as_text(row["order_id"])
        payment = _as_text(row["payment"])
        line_fields = (order_id, day.isoformat(), store_id, product_id, qty)
        key = (*line_fields, amount, payment)
        if key in seen:
            report.removed["6_duplicate_row"] += 1
            continue
        seen.add(key)
        cents = int(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) * 100)
        is_refund = int(cents < 0)
        kept.append((*line_fields, cents, payment, is_refund))
        report.kept_refund_rows += is_refund
        report.kept_sales_rows += int(cents > 0)
    report.kept_rows = len(kept)
    return kept, report


_SCHEMA = """
CREATE TABLE stores (store_id TEXT PRIMARY KEY, store_name TEXT, category TEXT, district TEXT);
CREATE TABLE products (product_id TEXT PRIMARY KEY, product_name TEXT,
                       product_category TEXT, unit_price REAL);
CREATE TABLE sales_clean (
    order_id TEXT, date TEXT, store_id TEXT, product_id TEXT,
    qty INTEGER, amount_cents INTEGER, payment TEXT, is_refund INTEGER
);
CREATE INDEX idx_clean_date ON sales_clean(date);
CREATE INDEX idx_clean_store ON sales_clean(store_id);
CREATE INDEX idx_clean_product ON sales_clean(product_id);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def build_clean_db(source: Path, target: Path) -> CleaningReport:
    """从只读的源库重建清洗表。返回清洗台账，供 `/api/health` 与数据质量面板使用。"""
    if not source.exists():
        raise FileNotFoundError("找不到源数据库：%s" % source)
    src = open_readonly(source)
    try:
        stores = [tuple(r) for r in src.execute("SELECT store_id, store_name, category, district FROM stores")]
        products = [
            tuple(r)
            for r in src.execute(
                "SELECT product_id, product_name, product_category, unit_price FROM products"
            )
        ]
        rows, report = clean_rows(
            src.execute("SELECT order_id, date, store_id, product_id, qty, amount, payment FROM sales"),
            {normalise_id(s[0]) for s in stores},
            {normalise_id(p[0]) for p in products},
        )
    finally:
        src.close()

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    out = sqlite3.connect(target)
    try:
        out.executescript(_SCHEMA)
        out.executemany("INSERT INTO stores VALUES (?,?,?,?)", stores)
        out.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
        out.executemany("INSERT INTO sales_clean VALUES (?,?,?,?,?,?,?,?)", rows)
        out.execute(
            "INSERT INTO meta VALUES ('cleaning_report', ?)",
            (json.dumps(report.as_dict(), ensure_ascii=False),),
        )
        out.execute("INSERT INTO meta VALUES ('source_db', ?)", (source.name,))
        out.commit()
    finally:
        out.close()
    return report
