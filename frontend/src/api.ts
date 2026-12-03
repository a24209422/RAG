const BASE = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

/** 頁尾要顯示現在打的是哪一台——設錯 VITE_API_URL 時這一行最快看出來。 */
export const API_BASE = BASE;

export type NewsTopic = "taiwan_supply_chain" | "global_ai";

export interface NewsSource {
  id: string;
  title: string;
  url: string;
  publisher: string;
  source_kind: "filing" | "company" | "media";
  claim_status: "confirmed" | "reported" | "unconfirmed";
  published_at: string;
  visible_at: string;
}

export interface NewsAskRequest {
  question: string;
  topic?: NewsTopic;
  as_of?: string;
  stock_selection?: StockSelection;
  analog_anchor_event_id?: string;
}

interface NewsStatement {
  text: string;
  source_ids: string[];
  evidence_kind?: "passage" | "summary";
}

export interface NewsAskResponse {
  status: "ok" | "insufficient";
  answer_mode: "evidence" | "generated";
  retrieval_mode: "keyword" | "hybrid";
  statements: NewsStatement[];
  timeline: (NewsStatement & { event_date: string | null; stage: string | null })[];
  sources: NewsSource[];
  stock_context?: StockAnswerContext | null;
  analog_context?: AnalogReport | null;
}

export interface AnalogReport {
  status: "ok" | "insufficient" | "missing_snapshot" | "missing_anchor";
  independent_events: number;
  anchors: { event_id: string; title: string; published_at: string }[];
  forecast_status: "unvalidated" | "needs_event" | "unavailable" | "available" | null;
  forecasts: {
    market: StockRef["market"];
    symbol: string;
    entry_day: string | null;
    observation_day: string | null;
    probability_outperform: number | null;
    backtest_events: number;
    evaluated_until: string | null;
    brier_gain_interval: [number, number] | null;
    reason: string | null;
  }[];
  statistics: {
    market: StockRef["market"];
    sessions: number;
    events: number;
    completed: number;
    pending: number;
    missing: number;
    stock_samples: number;
    rising_ratio: number | null;
    median_excess: string | null;
    excess_iqr: string | null;
  }[];
  cases: {
    event_id: string;
    stock: StockRef;
    public_at: string;
    news_url: string;
    evidence_url: string;
    base_day: string | null;
    windows: { sessions: number; trading_day: string | null; stock: ReturnLeg; benchmark: ReturnLeg }[];
  }[];
}

export async function askNews(input: NewsAskRequest, signal?: AbortSignal): Promise<NewsAskResponse> {
  const response = await fetch(BASE + "/news/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
    signal,
  });
  if (!response.ok) throw new Error(`查詢失敗（HTTP ${response.status}），請重試。`);
  return response.json() as Promise<NewsAskResponse>;
}

export interface FigureRef {
  id: string;
  kind: "photo" | "chart";
  page: number | null;
  period: string | null;
  news_id: string;
  news_title: string;
  credit: string;
  source_url: string;
}

export interface FigureAskResponse {
  status: "matched" | "ambiguous" | "not_found";
  figure: FigureRef | null;
  candidates: FigureRef[];
  answer: NewsAskResponse | null;
  message: string;
}

export async function askNewsImage(
  input: { image: Blob; question: string; topic?: NewsTopic; asOf?: string },
  signal?: AbortSignal,
): Promise<FigureAskResponse> {
  // 上傳要讓瀏覽器自己帶 multipart 的 boundary，所以不能手動設 Content-Type
  const form = new FormData();
  form.append("image", input.image);
  form.append("question", input.question);
  if (input.topic) form.append("topic", input.topic);
  if (input.asOf) form.append("as_of", input.asOf);
  const response = await fetch(BASE + "/news/ask-image", { method: "POST", body: form, signal });
  if (!response.ok) {
    // 400／502／503 的 detail 是後端寫給使用者看的原因，比 HTTP 狀態碼有用
    const body = await response.json().catch(() => null) as { detail?: unknown } | null;
    const detail = typeof body?.detail === "string" ? body.detail : "";
    throw new Error(detail || `查詢失敗（HTTP ${response.status}），請重試。`);
  }
  return response.json() as Promise<FigureAskResponse>;
}

export interface StockRef {
  market: "TW" | "US";
  symbol: string;
}

export interface StockSelection {
  news_id: string;
  stock: StockRef;
}

export interface StockAnswerContext {
  status: "resolved" | "ambiguous" | "insufficient";
  candidates: StockNewsCandidate[];
  detail: StockNewsDetail | null;
  evidence_kind: "passage" | "summary" | null;
}

export interface StockNewsCandidate {
  news_id: string;
  title: string;
  stock: StockRef;
  source_url: string;
  published_at: string;
}

export interface ReturnLeg {
  status: "available" | "pending" | "missing_calendar" | "missing_close" | "unverified_adjustment";
  base_price: string | null;
  close_price: string | null;
  return_ratio: string | null;
  base_source_url: string | null;
  close_source_url: string | null;
}

export interface StockNewsDetail extends StockNewsCandidate {
  public_at: string;
  precision: "datetime" | "date";
  summary: string;
  evidence: string | null;
  reaction: {
    stock: StockRef;
    benchmark: StockRef;
    base_day: string | null;
    windows: { sessions: 1 | 5; trading_day: string | null; stock: ReturnLeg; benchmark: ReturnLeg }[];
  } | null;
}

