"""Пошаговое воспроизведение получасовых оценок по базовой станции."""

import hashlib
import json
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
STEP = timedelta(minutes=30)
TEST_START = datetime(2014, 10, 1)
TEST_END = datetime(2014, 12, 1) - STEP
DEFAULT_AT = datetime(2014, 10, 24, 1)
DEFAULT_STATION = 753
# В station_mapping номера идут подряд. Не у каждой станции уже был сигнал на дату среза.
MAX_STATION = 3042
ACTIVE = ("open", "long_observed")
STATUS = {
    "open": "Открыт",
    "closed": "Закрыт",
    "long_observed": "Долгое ожидание подтверждено",
    "data_gap": "Пробел в данных сети",
    "censored": "Наблюдения закончились",
}
SHORT_STATUS = {
    **STATUS,
    "long_observed": "Долгий",
    "censored": "Нет данных",
    "data_gap": "Пропуск",
}
STYLE = """
<style>
.stApp {background:#f5f6f8;color:#182133}
[data-testid="stWidgetLabel"] {color:#36445a;font-weight:550}
[data-testid="stWidgetLabelRequired"] {display:none}
[data-testid="stMainBlockContainer"] {max-width:1450px;padding:var(--outage-top,5rem) 3% 1.5rem}
[data-testid="stPlotlyChart"] {background:white;border:1px solid #e1e4eb;border-radius:16px;overflow:hidden}
.outage-head {margin:0 0 16px;display:flex;align-items:center;gap:14px;flex-wrap:wrap;font-size:23px;font-weight:700}
.outage-head b {color:white;background:#e30611;padding:3px 9px;border-radius:6px;font-size:17px}
.outage-head small {margin-left:auto;font-size:13px;font-weight:500;color:#526078}
.outage-card {margin:16px 0;background:white;border:1px solid #e1e4eb;border-radius:16px;padding:18px 24px}
.outage-card .headline {display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:19px;font-weight:700}
.outage-card i {font-size:13px;font-weight:600;font-style:normal;padding:4px 10px;border-radius:7px;background:#edf2fa;color:#345079}
.outage-card i.high {background:#fff0f1;color:#c30a17}
.outage-card small {font-size:13px;font-weight:400;color:#55637b}
.outage-card section {display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin:15px 0}
.outage-card strong {display:block;font-size:clamp(20px,1.9vw,26px);font-weight:650;font-variant-numeric:tabular-nums}
.outage-card .reason {border-top:1px solid #e6eaf0;padding-top:12px;font-size:15px}
</style>
"""


def snapshot(updates: pl.DataFrame, at: datetime) -> pl.DataFrame:
    """Выбрать доступную историю до построения списков, сортировки и графиков."""
    return updates.filter(
        (pl.col("as_of_time") <= at) & pl.col("alert_time").is_between(TEST_START, at)
    ).sort("as_of_time")


def forecast_label(at, alert):
    return "Первый прогноз v1" if at == alert else "Пересчёт v2"


def history_charts(history: pl.DataFrame):
    def chart(field, label, title, color, scale):
        states = ACTIVE if scale == 1 else ("open",)
        points = history.filter(
            pl.col("status").is_in(states) & pl.col(field).is_finite()
        )
        values = (points[field] * scale).to_list()
        fig = go.Figure(
            go.Scatter(
                x=points["as_of_time"].to_list(),
                y=values,
                mode="lines+markers",
                line=dict(color=color, width=2.8),
                marker=dict(size=8, line=dict(width=1.5, color="white")),
                cliponaxis=False,
                fill="tozeroy",
                fillcolor=color + "12",
                text=[
                    forecast_label(at, alert)
                    for at, alert in points.select(
                        "as_of_time", "alert_time"
                    ).iter_rows()
                ],
                hovertemplate="%{text}<br>%{x|%d.%m %H:%M} · %{y:.1f}<extra></extra>",
            )
        )
        first, last = history["as_of_time"][0], history["as_of_time"][-1]
        fig.update_layout(
            template="plotly_white",
            height=298,
            margin=dict(l=24, r=25, t=54, b=16),
            title=dict(text=f"<b>{title}</b>", x=0.04, font_size=16),
            font=dict(family="Arial, sans-serif", color="#43516a", size=12),
            separators=", ",
            showlegend=False,
            xaxis=dict(
                title="Время расчёта",
                type="date",
                nticks=6,
                tickformat="%H:%M\n%d.%m",
                showgrid=False,
                range=[
                    min(first, last - STEP) - max(STEP, last - first) * 0.035,
                    last + max(STEP, last - first) * 0.035,
                ],
            ),
            yaxis=dict(
                title=label,
                ticklabelstandoff=6,
                gridcolor="#edf0f5",
                rangemode="tozero",
                range=[0, min(100, max(10, max(values, default=0) * 1.2))]
                if scale == 100
                else [0, max(5, max(values, default=0) * 1.24)],
            ),
        )
        if values:
            unit = " %" if scale == 100 else " мин"
            fig.add_annotation(
                x=points["as_of_time"][-1],
                y=values[-1],
                text=f"<b>{number(values[-1])}{unit}</b>",
                font=dict(color=color, size=13),
                showarrow=False,
                xanchor="right",
                xshift=-7,
                yshift=14 if scale == 1 or values[-1] < 85 else -14,
                bgcolor="rgba(255,255,255,.86)",
            )
        return fig

    return (
        chart(
            "predicted_remaining_minutes",
            "Оставшееся время, мин",
            "До следующего подключения",
            "#2866BD",
            1,
        ),
        chart(
            "long_outage_probability",
            "Риск долгого ожидания, %",
            "Риск долгого ожидания",
            "#E30611",
            100,
        ),
    )


def stamp(value):
    return value.strftime("%d.%m %H:%M")


def number(value):
    return f"{value:.1f}".replace(".", ",")


def card(row):
    status = row["status"]
    at = row["as_of_time"]
    high = row["is_high_priority"]
    alert = row["alert_time"]
    priority = "Высокий" if high else "Обычный"
    badge = ""
    if status in ACTIVE:
        badge = f'<i class="{"high" if high else ""}">{priority} приоритет</i>'
    info = f"Сигнал {stamp(alert)} · Срез {stamp(at - STEP)}–{stamp(at)}"
    info += f" · После сигнала {row['elapsed_since_alert_minutes']} мин"
    if status in ACTIVE:
        info += f" · {forecast_label(at, alert)}"
        probability = row["long_outage_probability"]
        risk = number(probability * 100) + " %" if status == "open" else "Порог пройден"
        start = at - timedelta(minutes=row["elapsed_gap_minutes"])
        origin = "по сетке" if row["gap_origin"] == "slot" else "конец сессии"
        info += f" · Начало перерыва {start:%d.%m %H:%M:%S} ({origin})"
        metrics = [
            ("Без активности, мин", number(row["elapsed_gap_minutes"])),
            ("Осталось, мин", number(row["predicted_remaining_minutes"])),
            ("Ожидаем подключение", stamp(row["expected_next_session_at"])),
            ("Прогноз перерыва, мин", number(row["predicted_total_gap_minutes"])),
            ("Риск долгого ожидания", risk),
        ]
        body = (
            "<section>"
            + "".join(
                f"<div><small>{label}</small><strong>{value}</strong></div>"
                for label, value in metrics
            )
            + "</section>"
        )
    else:
        body = "<section>Прогноз завершён. Ниже показана история расчётов.</section>"
    reason = escape(row.get("reason") or "Причина неясна")
    label = "Основание для проверки" if status in ACTIVE else "Итог наблюдения"
    html = (
        '<div class="outage-card">'
        f'<div class="headline">Станция №{row["station_id"]} <i>{STATUS[status]}</i>{badge}</div>'
        f"<small>{info}</small>{body}"
        f'<div class="reason"><b>{label}</b> · {reason}</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def move(step):
    state = st.session_state
    at = datetime.combine(state.day, state.clock) + STEP * step
    state.day, state.clock = at.date(), at.time()
    state.keep_signal = True


def controls():
    state = st.session_state
    try:
        start = datetime.fromisoformat(
            st.query_params.get("at", DEFAULT_AT.isoformat())
        )
        raw_station = st.query_params.get("station", str(DEFAULT_STATION))
        if len(raw_station) > len(str(MAX_STATION)) or not raw_station.isdecimal():
            raise ValueError
        station = int(raw_station)
        if (
            start.tzinfo
            or not TEST_START <= start <= TEST_END
            or not 1 <= station <= MAX_STATION
            or start.minute % 30
            or start.second
            or start.microsecond
        ):
            raise ValueError
    except ValueError:
        st.warning(
            f"Укажите номер станции от 1 до {MAX_STATION} и время с 01.10.2014 "
            "по 30.11.2014 с шагом 30 минут. Открыт исходный срез."
        )
        start, station = DEFAULT_AT, DEFAULT_STATION
        for key in ("day", "clock", "station", "priority", "signal", "keep_signal", "selection"):
            state.pop(key, None)
    state.setdefault("day", start.date())
    state.setdefault("clock", start.time())
    day, clock, back, forward, site, level, signal = st.columns(
        [1.35, 1, 0.95, 0.95, 1.1, 1.2, 2], vertical_alignment="bottom"
    )
    day.date_input(
        "Дата",
        key="day",
        format="DD.MM.YYYY",
        required=True,
        min_value=TEST_START,
        max_value=TEST_END,
    )
    clock.time_input("Время", key="clock", step=STEP, required=True)
    at = datetime.combine(state.day, state.clock)
    back.button(
        "← 30 мин",
        key="previous",
        on_click=move,
        args=(-1,),
        width="stretch",
        disabled=at <= TEST_START,
    )
    forward.button(
        "30 мин →",
        key="next",
        on_click=move,
        args=(1,),
        width="stretch",
        disabled=at >= TEST_END,
    )
    priority = level.selectbox(
        "Приоритет", ["Все", "Высокий", "Обычный"], key="priority"
    )
    return at, station, site, priority, signal


def read_history(folder: Path) -> pl.DataFrame:
    """Проверить выгрузку и прочитать готовые срезы без загрузки моделей."""
    path = folder / "outage_updates.parquet"
    manifest = json.loads((folder / "outage_manifest.json").read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), dict)
            or type(manifest.get("events")) is not int or type(manifest.get("updates")) is not int
            or not isinstance(manifest.get("model_version"), str)):
        raise ValueError("Неверная структура outage_manifest.json.")
    alerts = folder / "outage_alerts.parquet"
    if hashlib.sha256(alerts.read_bytes()).hexdigest() != manifest["sha256"][alerts.name]:
        raise ValueError("Контрольная сумма первичных сигналов не совпадает.")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["sha256"][path.name]:
        raise ValueError("Контрольная сумма истории не совпадает.")
    history = pl.read_parquet(content)
    if (manifest["model_version"] != "v1+v2" or manifest["events"] != 631
            or manifest["updates"] != 3106 or (history["evidence_as_of"].list.max() > history["as_of_time"]).any()):
        raise ValueError("Неверная версия или сведения из будущего.")
    if history.height != manifest["updates"] or not (
        history["model_version"] == manifest["model_version"]
    ).all():
        raise ValueError("Проверьте версию и число записей в выгрузке.")
    return history


def render_outage_panel(bundle: Path = ROOT / "reports" / "outages") -> None:
    st.html(STYLE)
    st.markdown(
        '<div class="outage-head"><b>МТС</b> Перерывы в работе станций'
        "<small>Независимая проверка · 01.10–30.11.2014</small></div>",
        unsafe_allow_html=True,
    )
    at, station, site, priority, signal = controls()
    try:
        history = snapshot(read_history(bundle), at)
    except (OSError, KeyError, ValueError, pl.exceptions.PolarsError) as error:
        st.error(f"Восстановите комплект dashboard/reports/outages/ по README_outages.md. {error}")
        return
    latest = history.unique(["station_id", "alert_time"], keep="last")
    if priority != "Все":
        latest = latest.filter(pl.col("is_high_priority") == (priority == "Высокий"))
    # При перемотке до первого сигнала номер остаётся подсказкой в поле ввода.
    stations = sorted(set(latest["station_id"].to_list()))
    selected = site.selectbox(
        "Станция",
        stations,
        index=stations.index(station) if station in stations else None,
        key="station",
        placeholder=str(station),
    )
    if selected is None:
        selected = station
    params = {"station": str(selected), "at": at.isoformat(timespec="minutes")}
    if st.query_params.to_dict() != params:
        st.query_params.from_dict(params)
    events = latest.filter(pl.col("station_id") == selected).sort(
        "alert_time", descending=True
    )
    choices = {
        r["alert_time"]: f"{stamp(r['alert_time'])} · {SHORT_STATUS[r['status']]}"
        for r in events.iter_rows(named=True)
    }
    # При перемотке продолжаем просмотр текущего события. При переходе
    # к другой дате или станции выбираем самый свежий доступный сигнал.
    state = st.session_state
    keep = state.pop("keep_signal", False)
    last = state.get("selection")
    if last != (at, selected, priority) and (
        not keep or state.get("signal") not in choices
    ):
        state.pop("signal", None)
    state.selection = (at, selected, priority)
    alert = signal.selectbox(
        "Первый сигнал",
        list(choices),
        format_func=choices.get,
        key="signal",
        placeholder="Нет сигналов",
        disabled=not choices,
    )
    if alert is None:
        st.info(
            "У выбранной станции пока нет сигналов с таким приоритетом. Измените фильтры или время."
        )
        return
    event = history.filter(
        (pl.col("station_id") == selected) & (pl.col("alert_time") == alert)
    )
    row = event.row(-1, named=True)
    if row["status"] in ACTIVE and row["as_of_time"] != at:
        st.info(
            "На выбранное время расчёта нет. Ниже показана история предыдущих оценок."
        )
    else:
        card(row)
    for col, fig in zip(st.columns(2), history_charts(event)):
        col.plotly_chart(fig, theme=None, config={"displayModeBar": False})
    st.caption(
        "При первом сигнале v1 определяет прогноз и приоритет. Каждые 30 минут v2 уточняет оставшееся время и риск. "
        "Приоритет сохраняется. Долгим считается ожидание от 253,62 мин после сигнала. "
        "Объяснения остаются гипотезами. Отсутствие сессий не подтверждает неисправность оборудования."
    )


st.set_page_config(page_title="Перерывы в работе станций", layout="wide")
render_outage_panel()
