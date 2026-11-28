import argparse
import math
import random
from calendar import monthrange
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Literal

from pydantic import Field

from news_rag.event_samples import EventSample, build_event_samples
from news_rag.models import Market
from news_rag.research_corpus import ResearchRow, digest, json_bytes, jsonl_bytes
from news_rag.store import NewsStore

PRICE_FEATURES = ("return_5", "return_20", "volatility_20")
NEWS_FEATURES = ("analog_excess_1", "analog_excess_5")
Horizon = Literal[1, 5]


class BacktestConfig(ResearchRow):
    start: date
    corpus_id: str
    market_batch_ids: dict[Market, str] = Field(default_factory=dict)
    minimum_events: int = Field(default=100, ge=100)
    bootstrap_draws: int = Field(default=2000, ge=100)
    seed: int = 42


class LogisticModel(ResearchRow):
    fields: list[str]
    centers: list[float]
    scales: list[float]
    weights: list[float]
    intercept: float
    calibration_intercept: float = 0.0
    calibration_slope: float = 1.0

    def logit(self, features: dict[str, float]) -> float:
        return self.intercept + sum(
            (features.get(name, center) - center) / scale * weight
            for name, center, scale, weight in zip(
                self.fields, self.centers, self.scales, self.weights, strict=True,
            )
        )

    def predict(self, features: dict[str, float]) -> float:
        return _sigmoid(self.calibration_intercept + self.calibration_slope * self.logit(features))


class Score(ResearchRow):
    brier: float
    accuracy: float
    calibration: list[tuple[int, float, float]]


class CohortReport(ResearchRow):
    market: Market
    sessions: Horizon
    events: int
    test_samples: int
    eligible_samples: int
    split_samples: dict[str, int] = Field(default_factory=dict)
    coverage: float
    excluded: dict[str, int]
    monthly: dict[str, float]
    scores: dict[str, Score]
    brier_gain_interval: tuple[float, float] | None
    qualified: bool
    reason: str
    model: LogisticModel | None = None


class BacktestReport(ResearchRow):
    config: BacktestConfig
    model_version: str
    sample_digest: str
    splits: tuple[datetime, datetime, datetime, datetime]
    cohorts: list[CohortReport]


@dataclass(frozen=True)
class _Row:
    event_id: str
    decision: datetime
    label_at: datetime
    label: int
    features: dict[str, float]


@dataclass(frozen=True)
class _Prediction:
    row: _Row
    baseline: float
    price: float
    news: float

    @property
    def gain(self) -> float:
        return (self.price - self.row.label) ** 2 - (self.news - self.row.label) ** 2


def _month(start: date, offset: int) -> datetime:
    months = start.year * 12 + start.month - 1 + offset
    year, month = divmod(months, 12)
    # 日界線固定在 UTC，避免兩市場用不同的評測切分。
    return datetime(year, month + 1, min(start.day, monthrange(year, month + 1)[1]), tzinfo=UTC)


def _features(sample: EventSample, *, news: bool) -> dict[str, float]:
    allowed = PRICE_FEATURES + NEWS_FEATURES if news else PRICE_FEATURES
    result = {name: item.value for name, item in sample.features.items() if name in allowed}
    if news:
        result.update({
            f"type={sample.event_type}": 1.0, f"relation={sample.relation}": 1.0,
            f"publisher={sample.publisher}": 1.0,
        })
    return result


def _sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-max(-35, min(35, value))))


def _fit(rows: list[_Row], *, news: bool) -> LogisticModel:
    prefix = PRICE_FEATURES + NEWS_FEATURES if news else PRICE_FEATURES
    categories = {key for row in rows for key in row.features if "=" in key} if news else set()
    fields = sorted(set(prefix) | categories)
    columns = [[row.features.get(name) for row in rows] for name in fields]
    observed = [[value for value in col if value is not None] for col in columns]
    # 類別缺值代表該列屬於另一類。行情缺值採訓練集平均。
    centers = [mean(col) if col and "=" not in name else 0.0
               for name, col in zip(fields, observed, strict=True)]
    scales = [pstdev(col) or 1.0 if col else 1.0 for col in observed]
    matrix = [
        [(row.features.get(name, center) - center) / scale
         for name, center, scale in zip(fields, centers, scales, strict=True)]
        for row in rows
    ]
    weights = [0.0] * len(fields)
    intercept = 0.0
    for _ in range(160):
        residuals = [
            _sigmoid(intercept + math.sumprod(weights, vector)) - row.label
            for row, vector in zip(rows, matrix, strict=True)
        ]
        intercept -= 0.15 * mean(residuals)
        for index, column in enumerate(zip(*matrix, strict=True)):
            gradient = math.sumprod(residuals, column) / len(rows) + 0.01 * weights[index]
            weights[index] -= 0.15 * gradient
    return LogisticModel(
        fields=fields, centers=centers, scales=scales, weights=weights, intercept=intercept,
    )


def _calibration(rows: list[_Row], splits, *, news: bool) -> dict[str, float]:
    train = [row for row in rows if row.label_at < splits[1]]
    valid = [row for row in rows if splits[1] <= row.decision < splits[2]]
    if len({row.label for row in train}) < 2 or len({row.label for row in valid}) < 2:
        return {}
    model = _fit(train, news=news)
    logits = [max(-10.0, min(10.0, model.logit(row.features))) for row in valid]
    intercept, slope = 0.0, 1.0
    for _ in range(100):
        residuals = [
            _sigmoid(intercept + slope * value) - row.label
            for value, row in zip(logits, valid, strict=True)
        ]
        intercept -= 0.05 * mean(residuals)
        gradient = math.sumprod(residuals, logits) / len(valid) + 0.01 * (slope - 1)
        slope = max(0.0, slope - 0.05 * gradient)
    return {"calibration_intercept": intercept, "calibration_slope": slope}


def _segment(when: datetime, splits: tuple[datetime, ...]) -> int | None:
    return next((i for i, (a, b) in enumerate(zip(splits, splits[1:], strict=False))
                 if a <= when < b), None)


def _rows(samples, market, sessions, splits, shared):
    excluded: Counter[str] = Counter()
    rows = []
    seen = set()
    for sample in samples:
        if sample.stock.market != market:
            continue
        decision = sample.decision_at
        if decision is None:
            excluded["unverified_availability"] += 1
            continue
        segment = _segment(decision, splits)
        if segment is None:
            excluded["outside_period"] += 1
            continue
        if sample.event_id in shared:
            excluded["cross_split_event"] += 1
            continue
        key = (sample.event_id, sample.security_id)
        if key in seen:
            excluded["duplicate"] += 1
            continue
        seen.add(key)
        if any(feature.available_at > decision or not math.isfinite(feature.value)
               for feature in sample.features.values()):
            excluded["future_feature"] += 1
            continue
        window = next((row for row in sample.forecast_windows if row.sessions == sessions), None)
        if window is None or window.label_available_at is None or window.outperformed is None:
            excluded["missing_label"] += 1
            continue
        if not decision < window.label_available_at < splits[segment + 1]:
            excluded["immature_label"] += 1
            continue
        rows.append(_Row(sample.event_id, decision, window.label_available_at,
                         int(window.outperformed), _features(sample, news=True)))
    return rows, dict(excluded)


def _predict_month(rows: list[_Row], left: datetime, right: datetime, calibrations):
    tests = [row for row in rows if left <= row.decision < right]
    testing_events = {row.event_id for row in tests}
    training = [row for row in rows if row.label_at < left and row.event_id not in testing_events]
    if len({row.label for row in training}) < 2:
        return []
    baseline = mean(row.label for row in training)
    price = _fit(training, news=False).model_copy(update=calibrations[False])
    news = _fit(training, news=True).model_copy(update=calibrations[True])
    return [_Prediction(row, baseline, price.predict(row.features), news.predict(row.features))
            for row in tests]


def _score(predictions: list[_Prediction], key: str) -> Score:
    pairs = [(getattr(row, key), row.row.label) for row in predictions]
    bins = defaultdict(list)
    for probability, label in pairs:
        bins[min(int(probability * 10), 9)].append((probability, label))
    return Score(
        brier=mean((probability - label) ** 2 for probability, label in pairs),
        accuracy=mean((probability >= 0.5) == label for probability, label in pairs),
        calibration=[
            (len(items), mean(value[0] for value in items), mean(value[1] for value in items))
            for _, items in sorted(bins.items())
        ],
    )


def _interval(predictions: list[_Prediction], config: BacktestConfig):
    event_month: dict[str, str] = {}
    blocks: dict[str, list[float]] = defaultdict(list)
    for item in predictions:
        month = event_month.setdefault(item.row.event_id, item.row.decision.strftime("%Y-%m"))
        blocks[month].append(item.gain)
    if len(blocks) < 2:
        return None
    totals = [(sum(items), len(items)) for items in blocks.values()]
    rng = random.Random(config.seed)
    draws = []
    for _ in range(config.bootstrap_draws):
        selected = rng.choices(totals, k=len(totals))
        draws.append(sum(item[0] for item in selected) / sum(item[1] for item in selected))
    draws.sort()
    return draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws))]


def _cohort(samples, market, sessions, config, splits, shared) -> CohortReport:
    rows, excluded = _rows(samples, market, sessions, splits, shared)
    segment_counts = Counter(_segment(row.decision, splits) for row in rows)
    split_samples = {key: segment_counts[index]
                     for index, key in enumerate(("train", "validation", "test"))}
    calibrations = {news: _calibration(rows, splits, news=news) for news in (False, True)}
    predictions, monthly = [], {}
    for offset in range(24, 36):
        start, end = _month(config.start, offset), _month(config.start, offset + 1)
        items = _predict_month(rows, start, end, calibrations)
        if items:
            predictions.extend(items)
            monthly[start.strftime("%Y-%m")] = mean(row.gain for row in items)
    events = len({row.row.event_id for row in predictions})
    if unscored := sum(splits[2] <= row.decision for row in rows) - len(predictions):
        excluded["no_training_classes"] = unscored
    interval = _interval(predictions, config)
    reason = "qualified"
    if events < config.minimum_events:
        reason = "insufficient_events"
    elif not all(calibrations.values()):
        reason = "missing_training_history"
    elif interval is None or interval[0] <= 0:
        reason = "no_verified_gain"
    qualified = reason == "qualified"
    total = len(rows) + sum(excluded.values()) - excluded.get("no_training_classes", 0)
    return CohortReport(
        market=market, sessions=sessions, events=events, test_samples=len(predictions),
        eligible_samples=len(rows), split_samples=split_samples,
        coverage=len(rows) / total if total else 0.0,
        excluded=excluded, monthly=monthly, qualified=qualified, reason=reason,
        scores={key: _score(predictions, key) for key in ("baseline", "price", "news")}
        if predictions else {}, brier_gain_interval=interval,
        model=_fit(rows, news=True).model_copy(update=calibrations[True]) if qualified else None,
    )


def run_backtest(samples: Sequence[EventSample], config: BacktestConfig) -> BacktestReport:
    splits = tuple(_month(config.start, offset) for offset in (0, 18, 24, 36))
    chronology = defaultdict(set)
    ordered = sorted(samples, key=lambda sample: (
        sample.decision_at or datetime.max.replace(tzinfo=UTC), sample.event_id,
        sample.stock.market, sample.security_id, sample.news_id,
    ))
    for row in ordered:
        if row.decision_at is not None:
            chronology[row.event_id].add(_segment(row.decision_at, splits))
    shared = {key for key, labels in chronology.items() if len(labels) > 1}
    sample_digest = digest(jsonl_bytes(ordered))
    version = digest(json_bytes({
        "algorithm": "walk-forward-logistic-v2", "samples": sample_digest,
        "config": config.model_dump(mode="json"),
    }))
    return BacktestReport(
        config=config, sample_digest=sample_digest, model_version=version, splits=splits,
        cohorts=[_cohort(ordered, market, sessions, config, splits, shared)
                 for market in ("TW", "US") for sessions in (1, 5)],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="以時間外資料驗證 AI 新聞特徵")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = BacktestConfig.model_validate_json(args.config.read_bytes())
    samples = build_event_samples(
        NewsStore(args.db), corpus_id=config.corpus_id, market_batch_ids=config.market_batch_ids,
    )
    report = run_backtest(samples, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json_bytes(report.model_dump(mode="json")))


if __name__ == "__main__":
    main()
