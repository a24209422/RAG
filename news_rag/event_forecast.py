from datetime import date, datetime

from news_rag.backtest_ai_events import PRICE_FEATURES, BacktestReport, Horizon, _features
from news_rag.event_samples import EventSample
from news_rag.models import Market
from news_rag.research_corpus import ResearchRow


class ForecastResult(ResearchRow):
    market: Market
    symbol: str
    sessions: Horizon
    decision_at: datetime | None
    entry_day: date | None
    observation_day: date | None
    probability_outperform: float | None = None
    backtest_events: int = 0
    model_version: str | None = None
    evaluated_until: datetime | None = None
    brier_gain_interval: tuple[float, float] | None = None
    reason: str | None = None


def forecast_event(
    sample: EventSample, sessions: Horizon, report: BacktestReport, *, corpus_id: str,
    as_of: datetime | None = None,
) -> ForecastResult:
    cohort = next(row for row in report.cohorts if
                  row.market == sample.stock.market and row.sessions == sessions)
    window = next((row for row in sample.forecast_windows if row.sessions == sessions), None)
    result = ForecastResult(
        market=sample.stock.market, symbol=sample.stock.symbol, sessions=sessions,
        decision_at=sample.decision_at, entry_day=sample.forecast_entry_session,
        observation_day=window.trading_day if window else None, backtest_events=cohort.events,
        model_version=report.model_version, evaluated_until=report.splits[-1],
        brier_gain_interval=cohort.brier_gain_interval,
    )
    reason = _unavailable(sample, report, corpus_id, result)
    label_at = window.label_available_at if window else None
    if as_of is not None and label_at is not None and label_at < as_of:
        reason = reason or "observation_completed"
    if reason is None and (not cohort.qualified or cohort.model is None):
        reason = cohort.reason
    if reason is not None or cohort.model is None:
        return result.model_copy(update={"reason": reason or "unvalidated"})
    if not set(sample.features).intersection(PRICE_FEATURES):
        return result.model_copy(update={"reason": "missing_price_features"})
    categories = {f"type={sample.event_type}", f"relation={sample.relation}"}
    if not categories.issubset(cohort.model.fields):
        return result.model_copy(update={"reason": "unsupported_event"})
    return result.model_copy(update={
        "probability_outperform": cohort.model.predict(_features(sample, news=True)),
    })


def _unavailable(sample, report, corpus_id, result):
    if corpus_id != report.config.corpus_id:
        return "snapshot_mismatch"
    batch = report.config.market_batch_ids.get(sample.stock.market)
    if batch is not None and sample.market_batch_id != batch:
        return "market_batch_mismatch"
    if sample.decision_at is None:
        return "unverified_availability"
    if sample.decision_at < report.splits[-1]:
        return "historical_decision"
    if any(feature.available_at > sample.decision_at for feature in sample.features.values()):
        return "future_feature"
    if result.entry_day is None or result.observation_day is None:
        return "missing_calendar"
    return None
