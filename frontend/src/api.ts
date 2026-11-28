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
}

interface NewsStatement {
  text: string;
  source_ids: string[];
}

export interface NewsAskResponse {
  status: "ok" | "insufficient";
  answer_mode: "evidence" | "generated";
  retrieval_mode: "keyword" | "hybrid";
  statements: NewsStatement[];
  timeline: (NewsStatement & { event_date: string | null; stage: string | null })[];
  sources: NewsSource[];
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
