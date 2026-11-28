import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  readStockNewsReaction,
  searchStockNews,
  type ReturnLeg,
  type StockNewsCandidate,
  type StockNewsDetail,
} from "../api";

const percent = new Intl.NumberFormat("zh-TW", {
  style: "percent", maximumFractionDigits: 2, signDisplay: "exceptZero",
});

const status = {
  pending: "觀察期尚未完成",
  missing_calendar: "缺少交易日資料",
  missing_close: "缺少收盤價",
  unverified_adjustment: "價格調整尚未核對",
};

function ReturnCell({ leg }: { leg: ReturnLeg }) {
  if (leg.status !== "available") return <td>{status[leg.status]}</td>;
  return (
    <td>
      <strong>{percent.format(Number(leg.return_ratio))}</strong>
      <div className="stock-quote-links">
        <a href={leg.base_source_url ?? undefined}>基準 {leg.base_price}</a>
        <a href={leg.close_source_url ?? undefined}>收盤 {leg.close_price}</a>
      </div>
    </td>
  );
}

export function StockReactionTable({ detail }: { detail: StockNewsDetail }) {
  const reaction = detail.reaction;
  return reaction ? (
        <div className="stock-table-wrap">
          <table>
            <caption>消息公布後的收盤變化 · 基準日 {reaction.base_day ?? "缺資料"}</caption>
            <thead>
              <tr>
                <th scope="col">觀察期</th>
                <th scope="col">{detail.stock.symbol}</th>
                <th scope="col">{reaction.benchmark.symbol === "SPY" ? "SPY（S&P 500 ETF）" : "加權股價指數"}</th>
              </tr>
            </thead>
            <tbody>
              {reaction.windows.map((window) => (
                <tr key={window.sessions}>
                  <th scope="row">第 {window.sessions} 個交易日 {window.trading_day ?? ""}</th>
                  <ReturnCell leg={window.stock} />
                  <ReturnCell leg={window.benchmark} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
  ) : <p>此市場尚無已匯入的行情。</p>;
}

function ReactionResult({ detail }: { detail: StockNewsDetail }) {
  return (
    <section className="stock-reaction-result" aria-label="股價反應結果">
      <h2><a href={detail.source_url}>{detail.title}</a></h2>
      <p>{detail.stock.market === "TW" ? "台股" : "美股"} {detail.stock.symbol} · 原始發布 {detail.published_at}</p>
      <p>
        分析基準時間 {detail.precision === "date" ? "依來源時區日終推定 " : ""}
        <time dateTime={detail.public_at}>{detail.public_at}</time>
      </p>
      <p>{detail.summary}</p>
      {detail.evidence && <blockquote>{detail.evidence}</blockquote>}
      <StockReactionTable detail={detail} />
    </section>
  );
}

export function StockNewsReaction() {
  const [query, setQuery] = useState("");
  const [candidates, setCandidates] = useState<StockNewsCandidate[]>([]);
  const [detail, setDetail] = useState<StockNewsDetail | null>(null);
  const [message, setMessage] = useState("");
  const active = useRef<AbortController | null>(null);
  const submittedAsOf = useRef<string | undefined>(undefined);
  useEffect(() => () => active.current?.abort(), []);

  function clear() {
    active.current?.abort();
    setCandidates([]);
    setDetail(null);
    setMessage("");
  }

  async function run(operation: (signal: AbortSignal) => Promise<void>) {
    active.current?.abort();
    const request = new AbortController();
    active.current = request;
    setDetail(null);
    setMessage("查詢中…");
    try {
      await operation(request.signal);
    } catch (cause) {
      if (!request.signal.aborted) {
        setMessage(cause instanceof Error ? cause.message : "查詢失敗，請重試。");
      }
    }
  }

  function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const asOf = String(new FormData(event.currentTarget).get("as_of") ?? "") || undefined;
    submittedAsOf.current = asOf;
    setCandidates([]);
    void run(async (signal) => {
      const result = await searchStockNews({ query, as_of: asOf }, signal);
      if (signal.aborted) return;
      setCandidates(result.candidates);
      setDetail(result.detail);
      setMessage(result.candidates.length ? "" : "找不到相符的已收錄新聞。");
    });
  }

  function select(candidate: StockNewsCandidate) {
    void run(async (signal) => {
      const result = await readStockNewsReaction({
        news_id: candidate.news_id, stock: candidate.stock, as_of: submittedAsOf.current,
      }, signal);
      if (signal.aborted) return;
      setDetail(result);
      setMessage("");
    });
  }

  return (
    <main className="stock-workspace">
      <h1>個股新聞與股價反應</h1>
      <form className="stock-search" onSubmit={search}>
        <label>標題、公司或股票代號
          <input value={query} maxLength={500} onChange={(event) => { clear(); setQuery(event.target.value); }} required />
        </label>
        <label>截止日（選填）
          <input type="date" name="as_of" onChange={clear} />
        </label>
        <button type="submit" disabled={!query.trim()}>查詢</button>
      </form>
      <p role="status">{message}</p>
      {candidates.length > 1 && (
        <ul className="stock-candidates" aria-label="選擇新聞和股票">
          {candidates.map((item) => (
            <li key={`${item.news_id}:${item.stock.market}:${item.stock.symbol}`}>
              <button type="button" onClick={() => select(item)}>
                {item.stock.market} {item.stock.symbol} · {item.title}
              </button>
            </li>
          ))}
        </ul>
      )}
      {detail && <ReactionResult detail={detail} />}
    </main>
  );
}
