from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Аномалии переходов", layout="wide")
st.title("Нетипичные переходы по расстоянию и паузе")
st.caption("Отдельных проверок редких маршрутов, частых переключений и длительности сессий пока нет. "
           "Например, переход на 50 км за 60 секунд пропускают оба метода.")
st.info("Июнь покрыт не полностью. Часть стартов 15 и 30 июня попала в следующие файлы "
        "и не вошла в соответствующие срезы. Показаны частоты сигналов. Без разметки точность неизвестна.")
source = Path(__file__).resolve().parent / "reports/anomalies/june_holdout_scores.parquet"
if not source.exists():
    st.error("Сначала запустите src/fit_anomalies.py из dashboard/ после подготовки пар по README_anomalies.md.")
    st.stop()


@st.cache_data
def load_scores(path, modified):
    return pd.read_parquet(path, columns=[
        "start_time", "distance_km", "gap_seconds", "if_score", "if_flag", "rule_flag"
    ])


df = load_scores(source, source.stat().st_mtime_ns)
both = df.if_flag & df.rule_flag
groups = {
    "Оба метода": both,
    "Только модель": df.if_flag & ~df.rule_flag,
    "Только правило": df.rule_flag & ~df.if_flag,
}
st.caption(f"Проверочная выборка · {df.start_time.min():%d.%m.%Y} — "
           f"{df.start_time.max():%d.%m.%Y} · {len(df):,} переходов")
for column, (label, mask) in zip(st.columns(3), groups.items()):
    column.metric(label, int(mask.sum()))

choice = st.selectbox("Какие события показать?", list(groups))
events = df.loc[groups[choice]].sort_values("if_score", ascending=False)
st.subheader("Число отмеченных переходов по дням")
days = pd.date_range(df.start_time.min().normalize(), df.start_time.max().normalize())
daily = events.groupby(events.start_time.dt.normalize()).size().reindex(days, fill_value=0)
st.bar_chart(daily.rename("Переходы"))
st.subheader("Примеры переходов")
st.caption("Первые 100 по оценке Isolation Forest. Положительная оценка означает срабатывание модели. "
           "Правило отмечает расстояние от 10 км при положительной паузе до 30 секунд включительно.")
st.dataframe(events.head(100)[["start_time", "distance_km", "gap_seconds", "if_score"]].rename(
    columns={"start_time": "Начало сессии", "distance_km": "Между вышками, км",
             "gap_seconds": "Пауза, с", "if_score": "Оценка модели"}
), hide_index=True)
st.caption("Расстояние рассчитано между точками подключения. Причина переключения требует отдельной проверки.")

comparison_path = source.with_name("june_period_comparison.csv")
if comparison_path.exists():
    st.subheader("Частота срабатываний по периодам")
    comparison = pd.read_csv(comparison_path).rename(columns={
        "period": "Период", "eligible": "Переходов", "model_pct": "Модель, %",
        "rule_pct": "Правило, %", "both_pct": "Оба метода, %",
    })
    st.dataframe(comparison.round(2), hide_index=True)
