import { useEffect, useRef, useState, type FormEvent } from "react";

import { askNews, type NewsAskResponse, type NewsSource, type NewsTopic, type StockSelection } from "../api";
import { StockReactionTable } from "./StockNewsReaction";
import { WorkspaceIcon } from "./WorkspaceIcon";

const examples = [
  { label: "黃仁勳離職後的股價", question: "黃仁勳離職後，NVIDIA 股價怎麼走？", topic: "", date: "" },
  { label: "黃仁勳離任與復職", question: "黃仁勳何時離任、何時復職？", topic: "global_ai", date: "" },
  { label: "11 月 20 日的代理 CEO", question: "誰代理 NVIDIA CEO？", topic: "global_ai", date: "2026-11-20" },
  { label: "Vera Rubin 台灣供應鏈", question: "Vera Rubin 涉及哪些台廠？", topic: "taiwan_supply_chain", date: "" },
] as const;

const topics: Record<NewsTopic | "", string> = {
  "": "全部新聞", taiwan_supply_chain: "台灣 AI 供應鏈", global_ai: "全球 AI 新聞",
};
const sourceKinds: Record<NewsSource["source_kind"], string> = {
  filing: "監管申報", company: "公司公告", media: "媒體報導",
};
const confirmation: Record<NewsSource["claim_status"], string> = {
  confirmed: "已確認", reported: "媒體報導", unconfirmed: "待確認",
};

interface NewsQuery {
  question: string;
  topic: NewsTopic | "";
  date: string;
  selection?: StockSelection;
}

interface HistoryEntry {
  id: number;
  query: NewsQuery;
  result: NewsAskResponse;
}

const blank: NewsQuery = { question: "", topic: "", date: "" };

function SourceList({ sources }: { sources: NewsSource[] }) {
  return <ol className="upgrade-findings news-sources">
    {sources.map((source, index) => (
      <li key={source.id} id={`news-source-${index + 1}`}>
        <a href={source.url} target="_blank" rel="noreferrer">{index + 1}. {source.title}</a>
        <small>{source.publisher} · {sourceKinds[source.source_kind]} · {confirmation[source.claim_status]} · 發布 {source.published_at.slice(0, 10)}</small>
      </li>
    ))}
  </ol>;
}

function NewsResult({ result, onSelect }: {
  result: NewsAskResponse;
  onSelect: (selection: StockSelection) => void;
}) {
  const stockContext = result.stock_context;
  const byId = new Map(result.sources.map((source, index) => [source.id, index + 1]));
  const links = (ids: string[]) => [...new Set(ids)].map((id) => {
    const number = byId.get(id);
    return number === undefined ? null : (
      <a className="news-cite" key={id} href={`#news-source-${number}`} aria-label={`來源 ${number}`}>
        {number}
      </a>
    );
  });

  return (
    <section className="scan-results result-panel" aria-labelledby="news-results">
      <div className="results-heading">
        <h2 id="news-results">{stockContext || result.answer_mode === "generated" ? "回答" : "相關證據"}</h2>
        <span className="result-count">
          {result.retrieval_mode === "hybrid" ? "混合檢索" : "全文搜尋"} · {result.answer_mode === "generated" ? "模型回答" : "本機證據"}
        </span>
      </div>
      {stockContext?.status === "ambiguous" && <>
        <p>找到多則符合的新聞或個股，請選擇要查的事件。</p>
        <ul className="news-statements">
          {stockContext.candidates.map(({ news_id, stock, title, published_at }) => (
            <li key={`${news_id}-${stock.market}-${stock.symbol}`}>
              <button type="button" className="secondary-action" onClick={() => onSelect({ news_id, stock })}>
                {title} · {stock.symbol} · {published_at.slice(0, 10)}
              </button>
            </li>
          ))}
        </ul>
      </>}
      {stockContext?.status === "insufficient" && (
        <p className="result-empty">找不到可核對的股票事件，請補上公司、公告名稱或日期後重查。</p>
      )}
      {result.status === "insufficient" && !stockContext && (
        <p className="result-empty">目前收錄的資料不足以回答這個問題。</p>
      )}
      {result.status === "ok" && <>
        {stockContext?.detail && <section aria-label="公告後股價變化">
          <h3>{stockContext.detail.title}</h3>
          <p>{stockContext.detail.stock.market === "TW" ? "台股" : "美股"} {stockContext.detail.stock.symbol} · 公開時間
            {stockContext.detail.precision === "date" ? "（依來源時區日終推定） " : " "}
            <time dateTime={stockContext.detail.public_at}>{stockContext.detail.public_at}</time>
          </p>
          <StockReactionTable detail={stockContext.detail} />
          <p>以上是公告後的實際走勢，單憑這段行情無法判定漲跌原因。</p>
          <h3>{stockContext.evidence_kind === "passage" ? "公告原文" : "新聞摘要"}</h3>
        </section>}
        <ul className="news-statements">
          {result.statements.map((item, index) => <li key={index}>{item.text} {links(item.source_ids)}</li>)}
        </ul>
        {!stockContext && <><h3>事件時間軸</h3>
        <ol className="news-timeline">
          {result.timeline.map((item, index) => (
            <li key={index}>
              <strong>{item.event_date ?? "事件日期未確認"}{item.stage ? ` · ${item.stage}` : ""}</strong>
              <p>{item.text} {links(item.source_ids)}</p>
            </li>
          ))}
        </ol></>}
        <h3>來源</h3>
        <SourceList sources={result.sources} />
      </>}
    </section>
  );
}

export function NewsAsk() {
  const [query, setQuery] = useState<NewsQuery>(blank);
  const [activeEntry, setActiveEntry] = useState<HistoryEntry | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyQuery, setHistoryQuery] = useState("");
  const [view, setView] = useState<"ask" | "sources">("ask");
  const [sidebarOpen, setSidebarOpen] = useState<boolean | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const active = useRef<AbortController | null>(null);
  const sequence = useRef(0);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => () => active.current?.abort(), []);

  function toggleSidebar() {
    setSidebarOpen((value) => !(value ?? window.matchMedia("(min-width: 641px)").matches));
  }

  function openHistory(item: HistoryEntry) {
    active.current?.abort();
    setPending(false);
    setError("");
    setQuery(item.query);
    setActiveEntry(item);
    setView("ask");
    if (window.matchMedia("(max-width: 640px)").matches) setSidebarOpen(false);
  }

  function startNew() {
    active.current?.abort();
    setPending(false);
    setError("");
    setQuery(blank);
    setActiveEntry(null);
    setView("ask");
    if (window.matchMedia("(max-width: 640px)").matches) setSidebarOpen(false);
    requestAnimationFrame(() => input.current?.focus());
  }

  async function submit(value: NewsQuery) {
    const request = { ...value, question: value.question.trim() };
    if (!request.question) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setQuery(request);
    setView("ask");
    setSettingsOpen(false);
    setPending(true);
    setError("");
    setActiveEntry(null);
    try {
      const result = await askNews({
        question: request.question, topic: request.topic || undefined, as_of: request.date || undefined,
        stock_selection: request.selection,
      }, controller.signal);
      if (controller.signal.aborted) return;
      const entry = { id: ++sequence.current, query: request, result };
      setActiveEntry(entry);
      setHistory((items) => [entry, ...items].slice(0, 30));
    } catch (failure) {
      if (!controller.signal.aborted) {
        setError(failure instanceof Error ? failure.message : "查詢失敗，請重試。");
      }
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submit({ ...query, selection: undefined });
  }

  const visibleHistory = history.filter((item) =>
    item.query.question.toLocaleLowerCase().includes(historyQuery.trim().toLocaleLowerCase()));
  const result = activeEntry?.result;

  return (
    <div className="workspace" data-sidebar={sidebarOpen === null ? "auto" : sidebarOpen ? "open" : "closed"}>
      <nav className="activity-rail" aria-label="工作區工具">
        <button type="button" aria-label="新聞工作區" title="新聞工作區"
          aria-pressed={view === "ask"} onClick={() => setView("ask")}><WorkspaceIcon name="scan" /></button>
        <button type="button" aria-label="快速設定" title="快速設定" aria-expanded={settingsOpen}
          aria-controls="news-settings" onClick={() => setSettingsOpen((open) => !open)}><WorkspaceIcon name="settings" /></button>
        <button type="button" aria-label="新增查詢" title="新增查詢" onClick={startNew}><WorkspaceIcon name="edit" /></button>
        <button type="button" aria-label="查詢歷史" title="查詢歷史" aria-controls="workspace-history"
          onClick={toggleSidebar}><WorkspaceIcon name="file" /></button>
        <button type="button" aria-label="新聞來源" title="新聞來源" aria-pressed={view === "sources"}
          onClick={() => setView("sources")}><WorkspaceIcon name="books" /></button>
      </nav>
      <aside className="workspace-history" id="workspace-history" aria-label="查詢歷史">
        <div className="workspace-name">新聞工作區</div>
        <div className="workspace-actions">
          <button className="new-scan" type="button" onClick={startNew}>＋ 新查詢</button>
          <button className="reload-history" type="button" aria-label="重新查詢" title="重新查詢"
            disabled={pending || !activeEntry} onClick={() => activeEntry && void submit(activeEntry.query)}>
            <WorkspaceIcon name="refresh" />
          </button>
        </div>
        <input className="history-filter" type="search" aria-label="搜尋查詢紀錄" placeholder="搜尋查詢…"
          value={historyQuery} onChange={(event) => setHistoryQuery(event.target.value)} />
        <div className="history-list">
          {visibleHistory.length ? <ul>
            {visibleHistory.map((item) => <li key={item.id}>
              <button type="button" title={item.query.question}
                aria-current={activeEntry?.id === item.id ? "true" : undefined}
                onClick={() => openHistory(item)}>
                <span>{item.query.question}</span>
                <small>{topics[item.query.topic]}{item.query.date ? ` · 截至 ${item.query.date}` : ""}</small>
              </button>
            </li>)}
          </ul> : <p className="history-empty">
            {historyQuery.trim() ? "找不到符合的紀錄。" : "本頁還沒有查詢紀錄。"}
          </p>}
        </div>
      </aside>
      <main className="analysis-main">
        <header className="analysis-header">
          <button type="button" className="quick-settings" aria-expanded={settingsOpen}
            aria-controls="news-settings" onClick={() => setSettingsOpen((open) => !open)}>
            快速設定 <WorkspaceIcon name="down" />
          </button>
          <button type="button" className="analysis-mode" aria-expanded={settingsOpen}
            aria-controls="news-settings" onClick={() => setSettingsOpen((open) => !open)}>
            {topics[query.topic]} <WorkspaceIcon name="settings" />
          </button>
          <div className="settings-popover news-settings" id="news-settings" hidden={!settingsOpen}>
            <label>主題<select value={query.topic} onChange={(event) => {
              const topic = event.currentTarget.value as NewsQuery["topic"];
              setQuery((current) => ({ ...current, topic }));
            }}>
              <option value="">全部新聞</option>
              <option value="taiwan_supply_chain">台灣 AI 供應鏈</option>
              <option value="global_ai">全球 AI 新聞</option>
            </select></label>
            <label>截至日期<input type="date" value={query.date}
              onInput={(event) => {
                const date = event.currentTarget.value;
                setQuery((current) => ({ ...current, date }));
              }} /></label>
            {query.date && <button type="button" onClick={() => setQuery({ ...query, date: "" })}>清除日期</button>}
          </div>
        </header>
        <button type="button" className="sidebar-handle" aria-controls="workspace-history"
          aria-label="切換查詢歷史" title="切換查詢歷史" onClick={toggleSidebar}><WorkspaceIcon name="left" /></button>
        <div className="scan-view" hidden={view !== "ask"}>
          <div className="scan-viewport" aria-live="polite" aria-busy={pending}>
            {!result && !pending && !error && <div className="scan-welcome">
              <div className="scan-logo" aria-hidden="true">AI</div>
              <h1>AI 新聞追蹤</h1>
              <nav className="news-examples" aria-label="範例問題">
                {examples.map((example) => <button className="secondary-action" key={example.label}
                  type="button" onClick={() => void submit(example)}>{example.label}</button>)}
              </nav>
            </div>}
            {pending && <p className="result-panel" role="status">正在查詢新聞證據…</p>}
            {error && <p className="upgrade-error" role="alert">
              {error} <button type="button" className="secondary-action" onClick={() => void submit(query)}>重試</button>
            </p>}
            {result && activeEntry && <NewsResult result={result}
              onSelect={(selection) => void submit({ ...activeEntry.query, selection })} />}
          </div>
          <form className="scan-composer news-composer" onSubmit={onSubmit}>
            <WorkspaceIcon name="scan" />
            <input ref={input} aria-label="想查什麼？" placeholder="輸入想查的新聞或股價問題…"
              value={query.question} maxLength={500}
              onChange={(event) => setQuery({ ...query, question: event.target.value, selection: undefined })} />
            <button className="scan-submit" type="submit" aria-label="查詢" title="查詢"
              disabled={!query.question.trim()}><WorkspaceIcon name="send" /></button>
          </form>
        </div>
        {view === "sources" && <div className="knowledge-view">
          <section className="scan-results" aria-labelledby="news-sources-title">
            <div className="results-heading"><h2 id="news-sources-title">新聞來源</h2></div>
            {result?.sources.length ? <SourceList sources={result.sources} />
              : <p className="result-empty">查詢後可在這裡查看引用來源。</p>}
          </section>
        </div>}
        <details className="workspace-help">
          <summary aria-label="查詢說明" title="查詢說明">?</summary>
          <p>使用快速設定選擇主題和截止日。截止日以台北時間計算，查詢歷史保留在目前頁面。</p>
        </details>
      </main>
    </div>
  );
}
