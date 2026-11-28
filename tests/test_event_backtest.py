from datetime import UTC, date, datetime, timedelta

import pytest

from news_rag.event_samples import EventSample, ForecastWindow, TimedFeature
from news_rag.models import StockRef
from news_rag.price_reaction import ReturnLeg


def example(index, decision, *, available=None, feature_at=None, event_id=None):
    leg = ReturnLeg(status="available")
    label_at = available or decision + timedelta(days=2)
    return EventSample(
        event_id=event_id or str(index), news_id=str(index),
        stock=StockRef(market="US", symbol="NVDA"), security_id="US:NVDA",
        event_type="model_pricing", relation="direct", publisher="Example",
        evidence_url="https://example.com/evidence", news_url="https://example.com/news",
        public_at=decision, decision_at=decision, history_windows=None,
        forecast_entry_session=decision.date(),
        forecast_windows=[ForecastWindow(
            sessions=1, trading_day=label_at.date(), stock=leg, benchmark=leg,
            label_available_at=label_at, outperformed=bool(index % 2),
        )],
        market_batch_id="fixed",
        features={"return_5": TimedFeature(value=index, available_at=feature_at or decision)},
    )


def test_backtest_purges_future_features_unmatured_labels_and_cross_split_events():
    from news_rag.backtest_ai_events import BacktestConfig, run_backtest

    config = BacktestConfig(start=date(2023, 1, 1), corpus_id="fixed", bootstrap_draws=100)
    train = datetime(2024, 1, 5, tzinfo=UTC)
    test = datetime(2025, 2, 5, tzinfo=UTC)
    result = run_backtest([
        example(1, train, feature_at=train + timedelta(days=1)),
        example(2, train, available=datetime(2024, 8, 1, tzinfo=UTC)),
        example(3, train, event_id="shared"), example(4, test, event_id="shared"),
        example(5, test), example(6, test + timedelta(days=10)),
    ], config)
    cohort = next(row for row in result.cohorts if row.market == "US" and row.sessions == 1)
    assert cohort.excluded["future_feature"] == 1
    assert cohort.excluded["immature_label"] == 1
    assert cohort.excluded["cross_split_event"] == 2
    assert cohort.events == 0
    assert not cohort.qualified
    assert cohort.model is None


def test_backtest_outputs_scores_and_leaves_ineligible_probability_empty():
    from news_rag.backtest_ai_events import BacktestConfig, run_backtest
    from news_rag.event_forecast import forecast_event

    config = BacktestConfig(start=date(2023, 1, 1), corpus_id="fixed", bootstrap_draws=100)
    first = datetime(2023, 1, 5, tzinfo=UTC)
    samples = [example(index, first + timedelta(days=12 * index)) for index in range(91)]
    report = run_backtest(samples, config)
    cohort = next(row for row in report.cohorts if row.market == "US" and row.sessions == 1)
    assert cohort.events > 0
    assert 0 <= cohort.scores["news"].brier <= 1
    assert cohort.monthly
    result = forecast_event(samples[-1], 1, report, corpus_id="fixed")
    assert result.probability_outperform is None
    assert result.reason in {"historical_decision", "insufficient_events"}
    assert report.model_version == run_backtest(samples, config).model_version
    assert cohort.scores["news"].brier == pytest.approx(cohort.scores["price"].brier, abs=0.015)


def test_validated_news_gain_can_release_probability_for_new_event():
    from news_rag.backtest_ai_events import BacktestConfig, run_backtest
    from news_rag.event_forecast import forecast_event

    config = BacktestConfig(start=date(2023, 1, 1), corpus_id="fixed", bootstrap_draws=100)
    first = datetime(2023, 1, 1, tzinfo=UTC)
    samples = [
        example(index, first + timedelta(days=3 * index)).model_copy(
            update={"relation": "supplier" if index % 2 else "direct"},
        )
        for index in range(365)
    ]
    report = run_backtest(samples, config)
    cohort = next(row for row in report.cohorts if row.market == "US" and row.sessions == 1)
    assert cohort.split_samples["train"] > 100
    assert cohort.split_samples["validation"] > 25
    assert cohort.qualified
    assert cohort.model.calibration_slope > 1
    new = example(367, datetime(2026, 1, 8, tzinfo=UTC)).model_copy(
        update={"relation": "supplier"},
    )
    forecast = forecast_event(new, 1, report, corpus_id="fixed")
    assert forecast.probability_outperform > 0.8
    assert forecast.backtest_events >= 100
