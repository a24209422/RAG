from dataclasses import dataclass
from math import isfinite
from statistics import median

import httpx

MODEL_PRICES = {"cohere/rerank-5-fast": 0.02, "cohere/rerank-5-pro": 0.05}


class CloudRerankError(RuntimeError):
    pass


@dataclass(frozen=True)
class CloudRanking:
    order: list[int]
    billed_units: dict[str, float]


class OpenRouterReranker:
    def __init__(self, client: httpx.Client, api_key: str, model: str):
        self.client = client
        self.api_key = api_key
        self.model = model

    def rank(self, query: str, texts: list[str]) -> CloudRanking:
        if len(texts) < 2:
            return CloudRanking(list(range(len(texts))), {})
        try:
            response = self.client.post(
                "https://openrouter.ai/api/v1/rerank",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "query": query, "documents": texts,
                      "top_n": len(texts)},
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            raise CloudRerankError("timeout") from None
        except httpx.HTTPStatusError as exc:
            raise CloudRerankError(f"http_{exc.response.status_code}") from None
        except httpx.RequestError:
            raise CloudRerankError("transport_error") from None
        return _parse_ranking(response, len(texts))


def _parse_ranking(response: httpx.Response, count: int) -> CloudRanking:
    try:
        data = response.json()
        order = [row["index"] for row in data["results"]]
        units = _billed_units(data.get("usage") or {})
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        raise CloudRerankError("invalid_response") from None
    if any(type(index) is not int for index in order) or sorted(order) != list(range(count)):
        raise CloudRerankError("invalid_response")
    return CloudRanking(order, units)


def _billed_units(billed: dict) -> dict[str, float]:
    return {key: value for key, value in billed.items()
            if type(value) in (int, float) and isfinite(value) and value >= 0}


def summarize_rounds(rounds: list[dict], *, primary: bool) -> dict:
    baseline = [row["baseline_p95"] for row in rounds]
    cloud = [row["cloud_p95"] for row in rounds]
    extra = median(cloud) - median(baseline)
    top3 = [row.get("top3", {}) for row in rounds]
    unstable_ids = sorted(key for key in top3[0]
                          if any(row.get(key) != top3[0][key] for row in top3[1:]))
    quality = not any(row["lost"] for row in rounds)
    if primary:
        quality = quality and all(len(row["gained"]) >= 2 and row["new_evidence_gains"]
                                  for row in rounds)
    if len(rounds) != 3 or any(row["failures"] for row in rounds):
        decision = "incomplete"
    elif unstable_ids:
        decision = "unstable"
    elif extra > 2:
        decision = "latency_fail"
    else:
        decision = "pass" if quality else "quality_fail"
    return {"baseline_p95_median": median(baseline),
            "baseline_p95_range": [min(baseline), max(baseline)],
            "cloud_p95_median": median(cloud), "cloud_p95_range": [min(cloud), max(cloud)],
            "extra_p95_seconds": extra, "top3_stable": not unstable_ids,
            "top3_unstable_ids": unstable_ids, "decision": decision}
