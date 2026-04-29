from __future__ import annotations

"""
多 Agent 驱动的连锁餐饮门店经营优化系统 - 单文件可运行 MVP

运行方式：
1. pip install fastapi uvicorn pydantic
2. python chain_restaurant_multi_agent_system.py
3. 浏览器打开 http://127.0.0.1:8000/docs

核心能力：
- 需求预测 Agent：预测未来 N 天门店订单量
- 库存 Agent：判断补货、缺货、损耗风险
- 排班 Agent：把订单预测转换为工时与班次建议
- 定价 Agent：根据毛利、趋势提出价格/套餐动作
- 体验 Agent：根据评分、投诉和天气识别体验问题
- 营销 Agent：根据需求缺口与体验状态分配预算
- 协调 Agent：串联长链推理，并做跨 Agent 冲突消解
"""

import json
import math
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

DB_PATH = Path(__file__).with_name("restaurant_ops.sqlite3")


# =========================================================
# 1. API 数据模型
# =========================================================

class OptimizeRequest(BaseModel):
    store_id: Optional[int] = Field(default=None, description="不填则优化全部门店")
    horizon_days: int = Field(default=7, ge=1, le=30, description="预测与优化天数")
    marketing_budget: float = Field(default=3000, ge=0, description="可分配营销预算")
    as_of: Optional[str] = Field(default=None, description="分析日期，格式 YYYY-MM-DD，不填默认今天")


class Recommendation(BaseModel):
    store_id: Optional[int]
    agent: str
    priority: str
    title: str
    action: str
    expected_impact: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    owner: str = "门店店长"


class AgentResult(BaseModel):
    agent: str
    summary: str
    confidence: float = Field(ge=0, le=1)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    recommendations: List[Recommendation] = Field(default_factory=list)


class OptimizeResponse(BaseModel):
    generated_at: str
    scope: str
    executive_summary: str
    conflict_resolutions: List[str]
    agent_results: List[AgentResult]
    final_recommendations: List[Recommendation]


@dataclass
class AgentContext:
    conn: sqlite3.Connection
    store_id: Optional[int]
    horizon_days: int
    marketing_budget: float
    as_of: date
    blackboard: Dict[str, Any]


# =========================================================
# 2. SQLite 数据库与示例数据
# =========================================================

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def dict_rows(rows: Iterable[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


def init_db(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS stores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            area TEXT NOT NULL,
            seats INTEGER NOT NULL,
            staff_base INTEGER NOT NULL,
            avg_ticket REAL NOT NULL,
            open_days INTEGER NOT NULL DEFAULT 7
        );

        CREATE TABLE IF NOT EXISTS daily_sales (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            store_id INTEGER NOT NULL,
            biz_date TEXT NOT NULL,
            orders INTEGER NOT NULL,
            revenue REAL NOT NULL,
            food_cost REAL NOT NULL,
            labor_cost REAL NOT NULL,
            rating REAL NOT NULL,
            complaints INTEGER NOT NULL,
            weather TEXT NOT NULL,
            is_holiday INTEGER NOT NULL,
            marketing_spend REAL NOT NULL,
            FOREIGN KEY(store_id) REFERENCES stores(id)
        );

        CREATE TABLE IF NOT EXISTS inventory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            store_id INTEGER NOT NULL,
            item_name TEXT NOT NULL,
            stock_qty REAL NOT NULL,
            unit TEXT NOT NULL,
            daily_usage_avg REAL NOT NULL,
            lead_time_days INTEGER NOT NULL,
            safety_stock REAL NOT NULL,
            unit_cost REAL NOT NULL,
            shelf_life_days INTEGER NOT NULL,
            FOREIGN KEY(store_id) REFERENCES stores(id)
        );

        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            store_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            hourly_cost REAL NOT NULL,
            skill_score REAL NOT NULL,
            availability TEXT NOT NULL,
            FOREIGN KEY(store_id) REFERENCES stores(id)
        );

        CREATE TABLE IF NOT EXISTS promotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            store_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            discount_rate REAL NOT NULL,
            budget REAL NOT NULL,
            channel TEXT NOT NULL,
            FOREIGN KEY(store_id) REFERENCES stores(id)
        );

        CREATE TABLE IF NOT EXISTS recommendation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            store_id INTEGER,
            agent TEXT NOT NULL,
            priority TEXT NOT NULL,
            title TEXT NOT NULL,
            action TEXT NOT NULL,
            expected_impact TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            owner TEXT NOT NULL
        );
        """
    )
    conn.commit()


def reset_and_seed(conn: sqlite3.Connection) -> None:
    """重置并生成一批可演示的数据。"""
    cur = conn.cursor()
    cur.executescript(
        """
        DELETE FROM recommendation_log;
        DELETE FROM promotions;
        DELETE FROM employees;
        DELETE FROM inventory;
        DELETE FROM daily_sales;
        DELETE FROM stores;
        DELETE FROM sqlite_sequence WHERE name IN ('stores','daily_sales','inventory','employees','promotions','recommendation_log');
        """
    )

    stores = [
        ("湖滨银泰店", "杭州", "商圈", 78, 14, 43.5, 7),
        ("未来科技城店", "杭州", "办公区", 56, 11, 39.0, 7),
        ("大学城店", "杭州", "校园", 48, 9, 32.0, 7),
        ("高铁东站店", "杭州", "交通枢纽", 62, 13, 41.0, 7),
    ]
    cur.executemany(
        "INSERT INTO stores(name, city, area, seats, staff_base, avg_ticket, open_days) VALUES(?,?,?,?,?,?,?)",
        stores,
    )

    today = date.today()
    weather_options = ["sunny", "sunny", "cloudy", "rainy"]
    for store_id in range(1, 5):
        base_orders = {1: 310, 2: 230, 3: 190, 4: 270}[store_id]
        ticket = {1: 43.5, 2: 39.0, 3: 32.0, 4: 41.0}[store_id]
        for d in range(60, 0, -1):
            biz_date = today - timedelta(days=d)
            weekday = biz_date.weekday()
            weekend_factor = 1.18 if weekday >= 5 and store_id in (1, 4) else 0.90 if weekday >= 5 and store_id == 2 else 1.0
            campus_factor = 1.20 if store_id == 3 and weekday in (4, 5) else 1.0
            holiday = 1 if d in (7, 18, 37) else 0
            holiday_factor = 1.25 if holiday else 1.0
            weather = random.choice(weather_options)
            weather_factor = 0.88 if weather == "rainy" and store_id in (1, 3) else 1.05 if weather == "rainy" and store_id == 2 else 1.0
            trend_factor = 1 + ((60 - d) / 60) * ({1: 0.06, 2: -0.03, 3: 0.12, 4: 0.02}[store_id])
            noise = random.uniform(0.90, 1.10)
            orders = int(base_orders * weekend_factor * campus_factor * holiday_factor * weather_factor * trend_factor * noise)
            revenue = orders * ticket * random.uniform(0.96, 1.08)
            food_cost_rate = {1: 0.34, 2: 0.37, 3: 0.39, 4: 0.35}[store_id] + random.uniform(-0.015, 0.018)
            labor_cost = {1: 2800, 2: 2250, 3: 1900, 4: 2600}[store_id] * random.uniform(0.94, 1.08)
            rating_base = {1: 4.55, 2: 4.30, 3: 4.20, 4: 4.42}[store_id]
            complaints = max(0, int(random.gauss({1: 2, 2: 4, 3: 5, 4: 3}[store_id], 1.4)))
            rating = max(3.6, min(4.9, rating_base - complaints * 0.025 + random.uniform(-0.06, 0.06)))
            marketing_spend = random.choice([0, 0, 200, 350, 500])
            cur.execute(
                """
                INSERT INTO daily_sales(store_id,biz_date,orders,revenue,food_cost,labor_cost,rating,complaints,weather,is_holiday,marketing_spend)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """,
                (store_id, biz_date.isoformat(), orders, revenue, revenue * food_cost_rate, labor_cost, rating, complaints, weather, holiday, marketing_spend),
            )

    inventory_items = [
        ("鸡腿肉", "kg", 0.18, 2, 25, 24.0, 3),
        ("牛肉片", "kg", 0.08, 3, 12, 52.0, 4),
        ("米饭", "kg", 0.22, 1, 30, 5.0, 12),
        ("青菜", "kg", 0.12, 1, 18, 7.0, 2),
        ("奶茶基底", "L", 0.10, 2, 16, 12.0, 5),
        ("打包盒", "个", 0.75, 3, 180, 0.45, 180),
    ]
    for store_id in range(1, 5):
        recent = cur.execute(
            "SELECT orders FROM daily_sales WHERE store_id=? ORDER BY biz_date DESC LIMIT 14",
            (store_id,),
        ).fetchall()
        last14 = mean([r[0] for r in recent]) if recent else 200
        for name, unit, usage_per_order, lead, safety, cost, shelf in inventory_items:
            usage = last14 * usage_per_order
            multiplier = random.choice([0.75, 0.95, 1.15, 1.60])
            if store_id == 3 and name in ("鸡腿肉", "青菜"):
                multiplier = 0.62
            if store_id == 1 and name in ("打包盒", "米饭"):
                multiplier = 1.85
            stock = usage * lead * multiplier + safety
            cur.execute(
                """
                INSERT INTO inventory(store_id,item_name,stock_qty,unit,daily_usage_avg,lead_time_days,safety_stock,unit_cost,shelf_life_days)
                VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (store_id, name, round(stock, 2), unit, round(usage, 2), lead, safety, cost, shelf),
            )

    roles = ["店长", "前厅", "后厨", "后厨", "收银", "备餐", "骑手协调"]
    for store_id in range(1, 5):
        staff_count = {1: 14, 2: 11, 3: 9, 4: 13}[store_id]
        for idx in range(staff_count):
            role = roles[idx % len(roles)]
            availability = "full" if idx < staff_count * 0.7 else "part_time"
            cur.execute(
                "INSERT INTO employees(store_id,name,role,hourly_cost,skill_score,availability) VALUES(?,?,?,?,?,?)",
                (store_id, f"员工{store_id}-{idx+1}", role, random.uniform(22, 38), random.uniform(3.5, 4.9), availability),
            )

    cur.execute(
        "INSERT INTO promotions(store_id,title,start_date,end_date,discount_rate,budget,channel) VALUES(?,?,?,?,?,?,?)",
        (3, "大学城工作日晚餐券", (today - timedelta(days=5)).isoformat(), (today + timedelta(days=5)).isoformat(), 0.12, 1800, "社群+外卖平台"),
    )
    conn.commit()


# =========================================================
# 3. 通用查询与计算函数
# =========================================================

def parse_day(s: Optional[str]) -> date:
    if not s:
        return date.today()
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="as_of 必须是 YYYY-MM-DD 格式") from exc


def get_store_ids(conn: sqlite3.Connection, store_id: Optional[int]) -> List[int]:
    cur = conn.cursor()
    if store_id is not None:
        row = cur.execute("SELECT id FROM stores WHERE id=?", (store_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"门店 {store_id} 不存在")
        return [store_id]
    return [r["id"] for r in cur.execute("SELECT id FROM stores ORDER BY id").fetchall()]


def recent_sales(conn: sqlite3.Connection, store_id: int, days: int = 28, as_of: Optional[date] = None) -> List[Dict[str, Any]]:
    as_of = as_of or date.today()
    rows = conn.execute(
        """
        SELECT * FROM daily_sales
        WHERE store_id=? AND biz_date < ?
        ORDER BY biz_date DESC
        LIMIT ?
        """,
        (store_id, as_of.isoformat(), days),
    ).fetchall()
    return dict_rows(rows)


def avg(values: Iterable[float], fallback: float = 0.0) -> float:
    values = [v for v in values if v is not None]
    return mean(values) if values else fallback


def trend_pct(values_chrono: List[float]) -> float:
    """简单趋势：后半段均值相对前半段均值的变化。"""
    if len(values_chrono) < 6:
        return 0.0
    half = len(values_chrono) // 2
    first = avg(values_chrono[:half], 1)
    second = avg(values_chrono[half:], 1)
    return (second - first) / max(first, 1)


def priority_by_score(score: float) -> str:
    if score >= 0.75:
        return "P0"
    if score >= 0.50:
        return "P1"
    if score >= 0.25:
        return "P2"
    return "P3"


def save_recommendations(conn: sqlite3.Connection, recs: List[Recommendation]) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    conn.executemany(
        """
        INSERT INTO recommendation_log(created_at,store_id,agent,priority,title,action,expected_impact,evidence_json,owner)
        VALUES(?,?,?,?,?,?,?,?,?)
        """,
        [
            (
                now,
                r.store_id,
                r.agent,
                r.priority,
                r.title,
                r.action,
                r.expected_impact,
                json.dumps(r.evidence, ensure_ascii=False),
                r.owner,
            )
            for r in recs
        ],
    )
    conn.commit()


# =========================================================
# 4. Agent 基类与专业 Agent
# =========================================================

class BaseAgent:
    name = "BaseAgent"

    def analyze(self, ctx: AgentContext) -> AgentResult:
        raise NotImplementedError


class DemandForecastAgent(BaseAgent):
    name = "DemandForecastAgent"

    def analyze(self, ctx: AgentContext) -> AgentResult:
        store_ids = get_store_ids(ctx.conn, ctx.store_id)
        forecasts: Dict[int, List[Dict[str, Any]]] = {}
        recommendations: List[Recommendation] = []

        for sid in store_ids:
            rows_desc = recent_sales(ctx.conn, sid, 42, ctx.as_of)
            rows = list(reversed(rows_desc))
            if not rows:
                continue

            recent_avg = avg([r["orders"] for r in rows[-14:]], 200)
            all_avg = avg([r["orders"] for r in rows], recent_avg)
            t = trend_pct([r["orders"] for r in rows])
            weekday_avg: Dict[int, float] = {}
            for wd in range(7):
                wd_orders = [
                    r["orders"]
                    for r in rows
                    if datetime.strptime(r["biz_date"], "%Y-%m-%d").weekday() == wd
                ]
                weekday_avg[wd] = avg(wd_orders, recent_avg)

            store_forecast = []
            for offset in range(1, ctx.horizon_days + 1):
                target = ctx.as_of + timedelta(days=offset)
                wd = target.weekday()
                weekday_factor = weekday_avg[wd] / max(all_avg, 1)
                trend_factor = max(0.85, min(1.20, 1 + t * 0.45))
                forecast_orders = int(recent_avg * weekday_factor * trend_factor)
                forecast_orders = max(30, forecast_orders)
                store_forecast.append(
                    {
                        "date": target.isoformat(),
                        "weekday": wd,
                        "forecast_orders": forecast_orders,
                        "baseline_recent_avg": round(recent_avg, 2),
                        "trend_pct": round(t, 4),
                    }
                )
            forecasts[sid] = store_forecast

            if t < -0.08:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority="P1",
                        title="订单趋势下滑预警",
                        action="拆解近 4 周订单下滑原因，优先检查差评、出餐时长、商圈流量和竞品活动；本周设置 2 个低折扣套餐做 AB 测试。",
                        expected_impact="预计 7 天内订单恢复 3%-6%，并避免盲目大额补贴。",
                        evidence={"trend_pct": round(t, 4), "recent_avg_orders": round(recent_avg, 1)},
                        owner="区域运营经理",
                    )
                )
            elif t > 0.10:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority="P2",
                        title="需求增长门店扩容提醒",
                        action="未来 7 天按预测销量上调备货和高峰班次，避免高增长带来的缺货与排队。",
                        expected_impact="预计降低高峰缺货率与差评风险。",
                        evidence={"trend_pct": round(t, 4), "recent_avg_orders": round(recent_avg, 1)},
                        owner="门店店长",
                    )
                )

        ctx.blackboard["demand_forecast"] = forecasts
        total = sum(day["forecast_orders"] for days in forecasts.values() for day in days)
        return AgentResult(
            agent=self.name,
            summary=f"完成 {len(forecasts)} 家门店未来 {ctx.horizon_days} 天销量预测，总预测订单 {total} 单。",
            confidence=0.78,
            metrics={"forecast_total_orders": total, "forecast_by_store": forecasts},
            recommendations=recommendations,
        )


class InventoryAgent(BaseAgent):
    name = "InventoryAgent"

    def analyze(self, ctx: AgentContext) -> AgentResult:
        forecasts: Dict[int, List[Dict[str, Any]]] = ctx.blackboard.get("demand_forecast", {})
        store_ids = get_store_ids(ctx.conn, ctx.store_id)
        recommendations: List[Recommendation] = []
        inventory_health: Dict[int, List[Dict[str, Any]]] = {}

        for sid in store_ids:
            forecast_days = forecasts.get(sid) or []
            forecast_daily_avg = avg([d["forecast_orders"] for d in forecast_days], fallback=0)
            sales_avg = avg([r["orders"] for r in recent_sales(ctx.conn, sid, 14, ctx.as_of)], fallback=forecast_daily_avg or 200)
            demand_ratio = forecast_daily_avg / max(sales_avg, 1)

            items = dict_rows(ctx.conn.execute("SELECT * FROM inventory WHERE store_id=? ORDER BY item_name", (sid,)).fetchall())
            store_health = []
            for item in items:
                adjusted_usage = item["daily_usage_avg"] * demand_ratio
                reorder_point = adjusted_usage * item["lead_time_days"] + item["safety_stock"]
                days_cover = item["stock_qty"] / max(adjusted_usage, 0.01)
                shortage_gap = reorder_point - item["stock_qty"]
                overstock_threshold = max(adjusted_usage * item["shelf_life_days"] * 0.85, reorder_point * 1.8)
                health = {
                    "item": item["item_name"],
                    "stock_qty": round(item["stock_qty"], 2),
                    "unit": item["unit"],
                    "adjusted_daily_usage": round(adjusted_usage, 2),
                    "days_cover": round(days_cover, 2),
                    "reorder_point": round(reorder_point, 2),
                }
                store_health.append(health)

                if shortage_gap > 0:
                    qty = math.ceil(shortage_gap * 1.10)
                    urgency = min(1.0, shortage_gap / max(reorder_point, 1))
                    recommendations.append(
                        Recommendation(
                            store_id=sid,
                            agent=self.name,
                            priority=priority_by_score(urgency),
                            title=f"{item['item_name']} 低于安全库存",
                            action=f"建议补货 {qty}{item['unit']}；若同城门店有富余库存，优先调拨，供应商采购作为备选。",
                            expected_impact="降低未来 3-5 天缺货概率，避免爆品断供导致订单损失。",
                            evidence={**health, "shortage_gap": round(shortage_gap, 2), "demand_ratio": round(demand_ratio, 3)},
                            owner="后厨主管",
                        )
                    )
                elif item["stock_qty"] > overstock_threshold and item["shelf_life_days"] <= 7:
                    waste_risk = min(1.0, item["stock_qty"] / max(overstock_threshold, 1) - 1)
                    recommendations.append(
                        Recommendation(
                            store_id=sid,
                            agent=self.name,
                            priority=priority_by_score(waste_risk),
                            title=f"{item['item_name']} 存在损耗风险",
                            action="将该原料绑定到限时套餐或员工餐消耗；未来 2 天暂停自动补货。",
                            expected_impact="预计降低 10%-25% 临期报损。",
                            evidence={**health, "overstock_threshold": round(overstock_threshold, 2)},
                            owner="门店店长",
                        )
                    )
            inventory_health[sid] = store_health

        ctx.blackboard["inventory_health"] = inventory_health
        return AgentResult(
            agent=self.name,
            summary=f"完成 {len(store_ids)} 家门店库存覆盖天数、补货点与损耗风险评估。",
            confidence=0.84,
            metrics={"inventory_health": inventory_health},
            recommendations=recommendations,
        )


class StaffingAgent(BaseAgent):
    name = "StaffingAgent"

    def analyze(self, ctx: AgentContext) -> AgentResult:
        forecasts: Dict[int, List[Dict[str, Any]]] = ctx.blackboard.get("demand_forecast", {})
        store_ids = get_store_ids(ctx.conn, ctx.store_id)
        recommendations: List[Recommendation] = []
        staffing_plan: Dict[int, Dict[str, Any]] = {}

        for sid in store_ids:
            forecast_daily_avg = avg([d["forecast_orders"] for d in forecasts.get(sid, [])], fallback=0)
            employees = dict_rows(ctx.conn.execute("SELECT * FROM employees WHERE store_id=?", (sid,)).fetchall())
            full = sum(1 for e in employees if e["availability"] == "full")
            part = len(employees) - full
            available_hours = full * 8 + part * 4
            required_hours = forecast_daily_avg * 4.2 / 60 * 1.18 + 10
            gap = required_hours - available_hours
            peak_staff = math.ceil(forecast_daily_avg / 55)
            plan = {
                "forecast_daily_orders": round(forecast_daily_avg, 1),
                "available_hours": round(available_hours, 1),
                "required_hours": round(required_hours, 1),
                "hour_gap": round(gap, 1),
                "suggested_peak_staff": peak_staff,
            }
            staffing_plan[sid] = plan

            if gap > 6:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority=priority_by_score(min(1, gap / 24)),
                        title="未来高峰人力不足",
                        action=f"未来 {ctx.horizon_days} 天午晚高峰各增加 1 名后厨/备餐兼职，或从低负荷门店调入支援；建议高峰在岗 {peak_staff} 人。",
                        expected_impact="预计缩短出餐等待 8%-15%，降低差评和退款。",
                        evidence=plan,
                        owner="排班负责人",
                    )
                )
            elif gap < -16:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority="P2",
                        title="排班存在冗余",
                        action="将低峰班次改为弹性备班，释放人力到备货、外卖打包或同城支援。",
                        expected_impact="预计降低 3%-6% 人工成本，同时不影响高峰服务能力。",
                        evidence=plan,
                        owner="排班负责人",
                    )
                )

        ctx.blackboard["staffing_plan"] = staffing_plan
        return AgentResult(
            agent=self.name,
            summary="完成预测订单到工时需求、班次缺口和高峰岗位数的换算。",
            confidence=0.76,
            metrics={"staffing_plan": staffing_plan},
            recommendations=recommendations,
        )


class PricingAgent(BaseAgent):
    name = "PricingAgent"

    def analyze(self, ctx: AgentContext) -> AgentResult:
        store_ids = get_store_ids(ctx.conn, ctx.store_id)
        recommendations: List[Recommendation] = []
        pricing_metrics: Dict[int, Dict[str, Any]] = {}

        for sid in store_ids:
            rows = recent_sales(ctx.conn, sid, 28, ctx.as_of)
            if not rows:
                continue
            revenue = sum(r["revenue"] for r in rows)
            food_cost = sum(r["food_cost"] for r in rows)
            labor_cost = sum(r["labor_cost"] for r in rows)
            orders = sum(r["orders"] for r in rows)
            avg_ticket = revenue / max(orders, 1)
            gross_margin = (revenue - food_cost) / max(revenue, 1)
            contribution_margin = (revenue - food_cost - labor_cost) / max(revenue, 1)
            t = trend_pct(list(reversed([r["orders"] for r in rows])))

            metrics = {
                "avg_ticket": round(avg_ticket, 2),
                "gross_margin": round(gross_margin, 4),
                "contribution_margin": round(contribution_margin, 4),
                "order_trend_pct": round(t, 4),
            }
            pricing_metrics[sid] = metrics

            if gross_margin < 0.62:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority="P1",
                        title="毛利率低于健康线",
                        action="将高成本 SKU 做配方复核；对低价格高成本单品上调 1-2 元，或改造成套餐加价购，不建议全店涨价。",
                        expected_impact="预计提升毛利率 1.5-3 个百分点，减少用户感知冲击。",
                        evidence=metrics,
                        owner="商品经理",
                    )
                )
            if t < -0.08 and gross_margin > 0.63:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority="P2",
                        title="可用小额券拉动低迷需求",
                        action="针对 18:00-20:00 低峰时段投放满减券或第二件半价，折扣率控制在 8%-12%。",
                        expected_impact="预计提升低峰订单 4%-8%，毛利仍可控。",
                        evidence=metrics,
                        owner="营销负责人",
                    )
                )

        ctx.blackboard["pricing_metrics"] = pricing_metrics
        return AgentResult(
            agent=self.name,
            summary="完成门店客单价、毛利率、贡献毛利与价格动作判断。",
            confidence=0.74,
            metrics={"pricing_metrics": pricing_metrics},
            recommendations=recommendations,
        )


class MarketingAgent(BaseAgent):
    name = "MarketingAgent"

    def analyze(self, ctx: AgentContext) -> AgentResult:
        store_ids = get_store_ids(ctx.conn, ctx.store_id)
        recommendations: List[Recommendation] = []
        marketing_scores: Dict[int, Dict[str, Any]] = {}

        total_need = 0.0
        store_need: Dict[int, float] = {}
        for sid in store_ids:
            rows = recent_sales(ctx.conn, sid, 28, ctx.as_of)
            if not rows:
                continue
            chronological = list(reversed(rows))
            order_trend = trend_pct([r["orders"] for r in chronological])
            avg_rating = avg([r["rating"] for r in rows], 4.3)
            complaints = avg([r["complaints"] for r in rows], 3)
            recent_spend = sum(r["marketing_spend"] for r in rows[:14])
            need = max(0, -order_trend * 100) + max(0, 4.35 - avg_rating) * 20 + max(0, complaints - 3) * 2
            store_need[sid] = need
            total_need += need
            marketing_scores[sid] = {
                "order_trend_pct": round(order_trend, 4),
                "avg_rating": round(avg_rating, 2),
                "avg_complaints": round(complaints, 2),
                "recent_14d_spend": round(recent_spend, 2),
                "need_score": round(need, 2),
            }

        for sid, need in store_need.items():
            if need <= 0:
                continue
            allocated = ctx.marketing_budget * need / max(total_need, 1)
            if allocated < 300:
                continue
            recommendations.append(
                Recommendation(
                    store_id=sid,
                    agent=self.name,
                    priority=priority_by_score(min(1, need / 20)),
                    title="本周本地化营销预算建议",
                    action=f"分配约 {allocated:.0f} 元预算：60% 用于老客复购券，25% 用于外卖平台曝光，15% 用于社群裂变；先跑 3 天小样本再放量。",
                    expected_impact="预计带来 2%-7% 增量订单，并沉淀可复用的门店投放参数。",
                    evidence={**marketing_scores[sid], "allocated_budget": round(allocated, 2)},
                    owner="区域营销",
                )
            )

        ctx.blackboard["marketing_scores"] = marketing_scores
        return AgentResult(
            agent=self.name,
            summary="完成门店营销需求评分与预算分配。",
            confidence=0.72,
            metrics={"marketing_scores": marketing_scores, "budget": ctx.marketing_budget},
            recommendations=recommendations,
        )


class CustomerExperienceAgent(BaseAgent):
    name = "CustomerExperienceAgent"

    def analyze(self, ctx: AgentContext) -> AgentResult:
        store_ids = get_store_ids(ctx.conn, ctx.store_id)
        recommendations: List[Recommendation] = []
        cx_metrics: Dict[int, Dict[str, Any]] = {}

        for sid in store_ids:
            rows = recent_sales(ctx.conn, sid, 21, ctx.as_of)
            if not rows:
                continue
            rating = avg([r["rating"] for r in rows], 4.3)
            complaints = avg([r["complaints"] for r in rows], 3)
            rainy_complaints = [r["complaints"] for r in rows if r["weather"] == "rainy"]
            normal_complaints = [r["complaints"] for r in rows if r["weather"] != "rainy"]
            rain_delta = avg(rainy_complaints, complaints) - avg(normal_complaints, complaints)
            metrics = {
                "avg_rating": round(rating, 2),
                "avg_complaints": round(complaints, 2),
                "rain_complaint_delta": round(rain_delta, 2),
            }
            cx_metrics[sid] = metrics

            if rating < 4.25 or complaints > 4.5:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority="P1",
                        title="顾客体验低于连锁健康线",
                        action="抽样复盘近 20 条差评，按出餐慢、口味波动、包装破损、服务态度四类归因；当天制定一个 SOP 修复动作并跟踪 7 天。",
                        expected_impact="预计评分提升 0.05-0.15，投诉率下降 10%-20%。",
                        evidence=metrics,
                        owner="督导经理",
                    )
                )
            if rain_delta > 1.2:
                recommendations.append(
                    Recommendation(
                        store_id=sid,
                        agent=self.name,
                        priority="P2",
                        title="雨天投诉显著升高",
                        action="雨天提前增加打包复核与防漏包装，外卖备注增加预计送达提示。",
                        expected_impact="预计降低雨天外卖破损和超时差评。",
                        evidence=metrics,
                        owner="门店店长",
                    )
                )

        ctx.blackboard["cx_metrics"] = cx_metrics
        return AgentResult(
            agent=self.name,
            summary="完成评分、投诉与天气场景下的体验风险分析。",
            confidence=0.70,
            metrics={"cx_metrics": cx_metrics},
            recommendations=recommendations,
        )


# =========================================================
# 5. 协调 Agent：长链推理、多 Agent 协作、冲突消解
# =========================================================

class CoordinatorAgent:
    def __init__(self) -> None:
        self.agents: List[BaseAgent] = [
            DemandForecastAgent(),
            InventoryAgent(),
            StaffingAgent(),
            PricingAgent(),
            CustomerExperienceAgent(),
            MarketingAgent(),
        ]

    def optimize(self, ctx: AgentContext) -> OptimizeResponse:
        results: List[AgentResult] = []
        all_recs: List[Recommendation] = []

        # 长链逻辑：需求预测 -> 库存/排班 -> 价格/CX/营销 -> 冲突消解 -> 最终建议
        for agent in self.agents:
            result = agent.analyze(ctx)
            results.append(result)
            all_recs.extend(result.recommendations)

        conflict_notes = self._resolve_conflicts(ctx, all_recs)
        final_recs = self._rank_and_deduplicate(all_recs)
        save_recommendations(ctx.conn, final_recs)

        p0 = sum(1 for r in final_recs if r.priority == "P0")
        p1 = sum(1 for r in final_recs if r.priority == "P1")
        scope = f"门店 {ctx.store_id}" if ctx.store_id else "全部门店"
        summary = (
            f"本次针对{scope}生成 {len(final_recs)} 条经营优化建议，"
            f"其中 P0 {p0} 条、P1 {p1} 条。系统先预测需求，再联动库存、排班、定价、体验和营销，"
            f"最后进行跨 Agent 冲突消解。"
        )

        return OptimizeResponse(
            generated_at=datetime.now().isoformat(timespec="seconds"),
            scope=scope,
            executive_summary=summary,
            conflict_resolutions=conflict_notes,
            agent_results=results,
            final_recommendations=final_recs,
        )

    def _resolve_conflicts(self, ctx: AgentContext, recs: List[Recommendation]) -> List[str]:
        notes: List[str] = []

        # 冲突 1：营销拉新 vs 库存短缺。
        shortage_store_ids = {
            r.store_id
            for r in recs
            if r.agent == "InventoryAgent" and r.priority in ("P0", "P1") and "低于安全库存" in r.title
        }
        for r in recs:
            if r.agent == "MarketingAgent" and r.store_id in shortage_store_ids:
                r.priority = "P2"
                r.action = "由于该店存在关键原料短缺风险，营销活动先限量投放；补货到位后再放量。" + r.action
                notes.append(f"门店 {r.store_id}：检测到营销拉新与库存短缺冲突，已将营销动作降级为限量测试。")

        # 冲突 2：价格促销 vs 毛利低。
        low_margin_store_ids = {
            r.store_id
            for r in recs
            if r.agent == "PricingAgent" and "毛利率低于健康线" in r.title
        }
        for r in recs:
            if r.store_id in low_margin_store_ids and ("折扣" in r.action or "满减" in r.action or "半价" in r.action):
                r.action += " 注意：该店毛利偏低，所有促销折扣率必须控制在 8% 以内，并优先使用套餐加价购。"
                notes.append(f"门店 {r.store_id}：检测到促销与毛利冲突，已加入折扣上限约束。")

        # 协同 3：跨店调拨建议。
        inventory_health: Dict[int, List[Dict[str, Any]]] = ctx.blackboard.get("inventory_health", {})
        for r in recs:
            if r.agent != "InventoryAgent" or "低于安全库存" not in r.title or not r.store_id:
                continue
            item = r.evidence.get("item")
            if not item:
                continue
            donors: List[Tuple[int, float]] = []
            for sid, items in inventory_health.items():
                if sid == r.store_id:
                    continue
                for it in items:
                    if it.get("item") == item and it.get("days_cover", 0) >= 5:
                        donors.append((sid, it.get("days_cover", 0)))
            if donors:
                donors.sort(key=lambda x: x[1], reverse=True)
                donor_sid, cover = donors[0]
                r.action += f" 系统建议优先从门店 {donor_sid} 调拨，该店当前覆盖约 {cover:.1f} 天。"
                notes.append(f"门店 {r.store_id}：{item} 可从门店 {donor_sid} 调拨，减少采购等待。")

        return notes

    def _rank_and_deduplicate(self, recs: List[Recommendation]) -> List[Recommendation]:
        priority_rank = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}
        seen = set()
        unique: List[Recommendation] = []
        for r in sorted(recs, key=lambda x: (priority_rank.get(x.priority, 9), x.store_id or 0, x.agent, x.title)):
            key = (r.store_id, r.agent, r.title)
            if key in seen:
                continue
            seen.add(key)
            unique.append(r)
        return unique[:50]


# =========================================================
# 6. FastAPI 接口
# =========================================================

app = FastAPI(
    title="多 Agent 驱动的连锁餐饮门店经营优化系统",
    description="MVP：需求预测、库存补货、排班、定价、营销与顾客体验多 Agent 协同优化。",
    version="1.0.0",
)


@app.on_event("startup")
def startup() -> None:
    conn = get_conn()
    init_db(conn)
    count = conn.execute("SELECT COUNT(*) AS c FROM stores").fetchone()["c"]
    if count == 0:
        reset_and_seed(conn)
    conn.close()


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "db": str(DB_PATH)}


@app.post("/seed/reset")
def reset_seed() -> Dict[str, Any]:
    conn = get_conn()
    init_db(conn)
    reset_and_seed(conn)
    stores = conn.execute("SELECT COUNT(*) AS c FROM stores").fetchone()["c"]
    conn.close()
    return {"message": "示例数据已重置", "stores": stores}


@app.get("/stores")
def list_stores() -> List[Dict[str, Any]]:
    conn = get_conn()
    init_db(conn)
    rows = dict_rows(conn.execute("SELECT * FROM stores ORDER BY id").fetchall())
    conn.close()
    return rows


@app.get("/stores/{store_id}/metrics")
def store_metrics(store_id: int, days: int = Query(default=14, ge=1, le=60)) -> Dict[str, Any]:
    conn = get_conn()
    init_db(conn)
    store = conn.execute("SELECT * FROM stores WHERE id=?", (store_id,)).fetchone()
    if not store:
        conn.close()
        raise HTTPException(status_code=404, detail="门店不存在")
    rows = recent_sales(conn, store_id, days + 1)
    if not rows:
        conn.close()
        return {"store": dict(store), "metrics": {}, "daily": []}
    orders = [r["orders"] for r in rows[:days]]
    revenue = [r["revenue"] for r in rows[:days]]
    rating = [r["rating"] for r in rows[:days]]
    complaints = [r["complaints"] for r in rows[:days]]
    metrics = {
        "avg_daily_orders": round(avg(orders), 1),
        "avg_daily_revenue": round(avg(revenue), 2),
        "avg_rating": round(avg(rating), 2),
        "avg_complaints": round(avg(complaints), 2),
        "order_trend_pct": round(trend_pct(list(reversed(orders))), 4),
    }
    inventory = dict_rows(conn.execute("SELECT * FROM inventory WHERE store_id=? ORDER BY item_name", (store_id,)).fetchall())
    conn.close()
    return {"store": dict(store), "metrics": metrics, "inventory": inventory, "daily": rows[:days]}


@app.post("/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest) -> OptimizeResponse:
    conn = get_conn()
    init_db(conn)
    ctx = AgentContext(
        conn=conn,
        store_id=req.store_id,
        horizon_days=req.horizon_days,
        marketing_budget=req.marketing_budget,
        as_of=parse_day(req.as_of),
        blackboard={},
    )
    response = CoordinatorAgent().optimize(ctx)
    conn.close()
    return response


@app.get("/recommendations")
def recommendations(limit: int = Query(default=30, ge=1, le=100)) -> List[Dict[str, Any]]:
    conn = get_conn()
    init_db(conn)
    rows = dict_rows(
        conn.execute(
            "SELECT * FROM recommendation_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    )
    for r in rows:
        r["evidence"] = json.loads(r.pop("evidence_json"))
    conn.close()
    return rows


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "name": "多 Agent 驱动的连锁餐饮门店经营优化系统",
        "usage": {
            "reset_seed": "POST /seed/reset",
            "stores": "GET /stores",
            "store_metrics": "GET /stores/1/metrics?days=14",
            "optimize_all": "POST /optimize body={\"horizon_days\":7,\"marketing_budget\":3000}",
            "optimize_one": "POST /optimize body={\"store_id\":3,\"horizon_days\":7,\"marketing_budget\":1200}",
            "docs": "打开 /docs 查看 Swagger 调试页面",
        },
    }


if __name__ == "__main__":
    import uvicorn

    init_conn = get_conn()
    init_db(init_conn)
    if init_conn.execute("SELECT COUNT(*) AS c FROM stores").fetchone()["c"] == 0:
        reset_and_seed(init_conn)
    init_conn.close()
    uvicorn.run("chain_restaurant_multi_agent_system:app", host="0.0.0.0", port=8000, reload=True)
