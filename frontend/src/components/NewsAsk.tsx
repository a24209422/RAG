import { useEffect, useRef, useState, type ChangeEvent, type ClipboardEvent, type FormEvent } from "react";

import { askNews, askNewsImage, type AnalogReport, type FigureAskResponse, type FigureRef, type NewsAskResponse, type NewsSource, type NewsTopic, type ReturnLeg, type StockSelection } from "../api";
import { StockReactionTable } from "./StockReactionTable";
import { WorkspaceIcon } from "./WorkspaceIcon";

const examples = [
  { label: "黃仁勳離職後的股價", question: "黃仁勳離職後，NVIDIA 股價怎麼走？", topic: "", date: "" },
  { label: "AI 模型降價的歷史類例", question: "AI 模型降價後，台美股供應商過去通常怎麼走？", topic: "", date: "" },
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
  anchor?: string;
  // 放在查詢裡，重試與重新查詢才會帶著同一張圖
  image?: File;
}

interface HistoryEntry {
  id: number;
  query: NewsQuery;
  // 圖片問答沒認出來時沒有回答，所以 result 可能是空的，認圖結果另外放
  result: NewsAskResponse | null;
  figure?: FigureAskResponse;
}

const blank: NewsQuery = { question: "", topic: "", date: "" };
const percent = new Intl.NumberFormat("zh-TW", { style: "percent", maximumFractionDigits: 2 });
const analogStatus: Record<string, string> = {
  pending: "觀察期未完成", missing_calendar: "缺交易日程",
  missing_close: "缺收盤價", unverified_adjustment: "公司行動待核對",
  observation_completed: "該觀察期已完成，可查實際走勢",
  snapshot_mismatch: "新聞快照與回測版本不同",
  market_batch_mismatch: "行情批次與回測版本不同",
  unverified_availability: "新聞或股票關聯的可用時間待核對",
  historical_decision: "決策時間早於回測完成日",
  future_feature: "特徵的可用時間晚於決策時間",
  insufficient_events: "回測事件數不足",
  missing_training_history: "訓練或校準期間的帶標籤事件不足",
  missing_price_features: "起算前的行情特徵不足",
  unsupported_event: "模型尚無適用的事件類型或股票關聯",
  no_verified_gain: "新聞特徵的回測增益未達門檻",
};

function formatRatio(value: string | number | null) {
  return value === null ? "—" : percent.format(Number(value));
}

function CaseReturn({ leg }: { leg: ReturnLeg }) {
  if (leg.return_ratio === null) return <>{analogStatus[leg.status] ?? "缺資料"}</>;
  return <>{formatRatio(leg.return_ratio)} {leg.base_source_url && (
    <a href={leg.base_source_url} target="_blank" rel="noreferrer">起算價</a>
  )} {leg.close_source_url && (
    <a href={leg.close_source_url} target="_blank" rel="noreferrer">觀察價</a>
  )}</>;
}

function AnalogResults({ report, onAnchor }: { report: AnalogReport; onAnchor: (id: string) => void }) {
  return <section aria-label="歷史事件類例">
    <h3>歷史事件類例</h3>
    {report.status === "missing_snapshot" ? <p>尚未匯入研究快照。</p> :
      report.status === "missing_anchor" ? <p>在所選日期查無指定的錨定事件。</p> :
      <p>共 {report.independent_events} 件獨立事件。{report.status === "insufficient" && "完成觀察的獨立事件仍少，統計僅供核對案例。"}</p>}
    {report.statistics.length > 0 && <div className="stock-table-wrap">
      <table>
        <caption>各市場觀察期統計</caption>
        <thead><tr>
          <th scope="col">市場</th><th scope="col">交易日</th><th scope="col">事件</th>
          <th scope="col">完成</th><th scope="col">待完成</th><th scope="col">缺資料</th>
          <th scope="col">個股樣本</th><th scope="col">上漲比例</th>
          <th scope="col">超額報酬中位數</th><th scope="col">四分位距</th>
        </tr></thead>
        <tbody>{report.statistics.map((row) => <tr key={`${row.market}-${row.sessions}`}>
          <th scope="row">{row.market === "TW" ? "台股" : "美股"}</th>
          <td>{row.sessions}</td><td>{row.events}</td><td>{row.completed}</td>
          <td>{row.pending}</td><td>{row.missing}</td><td>{row.stock_samples}</td>
          <td>{formatRatio(row.rising_ratio)}</td><td>{formatRatio(row.median_excess)}</td>
          <td>{formatRatio(row.excess_iqr)}</td>
        </tr>)}</tbody>
      </table>
    </div>}
    {report.cases.length > 0 && <ul className="news-statements">
      {report.cases.map((item) => <li key={`${item.event_id}-${item.stock.market}-${item.stock.symbol}`}>
        <strong>{item.stock.symbol} · {item.public_at.slice(0, 10)}</strong>{" "}
        <a href={item.news_url} target="_blank" rel="noreferrer">新聞</a>{" · "}
        <a href={item.evidence_url} target="_blank" rel="noreferrer">股票關聯</a>
        {item.windows.length === 0 && <p>缺行情批次</p>}
        {item.windows.map(({ sessions, trading_day, stock, benchmark }) =>
          <p key={sessions}>第 {sessions} 個交易日
            {item.base_day && trading_day && `（${item.base_day} 至 ${trading_day}）`}
            {" · "}個股 <CaseReturn leg={stock} /> · 基準 <CaseReturn leg={benchmark} /></p>,
        )}
      </li>)}
    </ul>}
    {report.forecast_status && <section aria-label="方向預測">
      <h3>方向預測</h3>
      {report.forecast_status === "unvalidated" && <p>尚無通過展示門檻的回測報告。</p>}
      {report.forecast_status === "needs_event" && <p>需指定一則已確認的事件才能核對預測條件。</p>}
      {report.forecast_status === "unavailable" && report.forecasts.length === 0 && <p>事件缺可核對的股票關聯。</p>}
      {report.anchors.length > 0 && <ul className="news-statements">
        {report.anchors.map((event) => <li key={event.event_id}>
          <button type="button" className="secondary-action" onClick={() => onAnchor(event.event_id)}>
            {event.title} · {event.published_at.slice(0, 10)}
          </button>
        </li>)}
      </ul>}
      {report.forecasts.map((forecast) => <p key={`${forecast.market}-${forecast.symbol}`}>
        {forecast.symbol} · {forecast.probability_outperform === null ?
          analogStatus[forecast.reason ?? ""] ?? "資料不足" :
          `${forecast.entry_day} 至 ${forecast.observation_day} 跑贏基準的機率 ${formatRatio(forecast.probability_outperform)}`}
        {forecast.backtest_events > 0 && ` · 回測 ${forecast.backtest_events} 件，截止 ${forecast.evaluated_until?.slice(0, 10)}`}
        {forecast.brier_gain_interval && ` · Brier 增益 95% 區間 ${forecast.brier_gain_interval.map((value) => value.toFixed(4)).join(" 至 ")}`}
      </p>)}
    </section>}
  </section>;
}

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

function figureLabel(figure: FigureRef) {
  if (figure.kind === "photo") return "照片";
  const page = figure.page === null ? "簡報" : `簡報第 ${figure.page} 頁`;
  return figure.period ? `${page} · ${figure.period}` : page;
}

function FigureCard({ figure }: { figure: FigureRef }) {
  return <>
    <strong>{figure.news_title}</strong>
    <small> · {figureLabel(figure)} · {figure.credit} · </small>
    <a href={figure.source_url} target="_blank" rel="noreferrer">原始連結</a>
  </>;
}

function FigureResult({ figure }: { figure: FigureAskResponse }) {
  if (figure.status === "matched" && figure.figure) {
    return <section className="scan-results result-panel" aria-label="認出的圖片">
      <div className="results-heading"><h2>認出的圖片</h2></div>
      <p className="figure-ref"><FigureCard figure={figure.figure} /></p>
    </section>;
  }
  return <section className="scan-results result-panel" aria-label="圖片辨識結果">
    <p className="result-empty">{figure.message}</p>
    {figure.status === "ambiguous" && figure.candidates.length > 0 && <>
      <h3>可能的場次</h3>
      <ul className="news-statements">
        {figure.candidates.map((candidate) => <li key={candidate.id} className="figure-ref">
          <FigureCard figure={candidate} />
        </li>)}
      </ul>
    </>}
  </section>;
}

function NewsResult({ result, onSelect, onAnchor }: {
  result: NewsAskResponse;
  onSelect: (selection: StockSelection) => void;
  onAnchor: (id: string) => void;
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
      {result.analog_context && <AnalogResults report={result.analog_context} onAnchor={onAnchor} />}
      {result.status === "insufficient" && !stockContext && !result.analog_context && (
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
          {result.statements.map((item, index) => (
            <li key={index}>
              {item.evidence_kind && <strong>{item.evidence_kind === "passage" ? "原文片段" : "摘要"}　</strong>}
              {item.text} {links(item.source_ids)}
            </li>
          ))}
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
  const fileInput = useRef<HTMLInputElement>(null);
  // 圖片送出後就從輸入框拿掉，重試要靠這裡記住的那次查詢才會帶著同一張圖
  const lastRequest = useRef<NewsQuery>(blank);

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
    lastRequest.current = request;
    // 圖片只跟這一次查詢走：留在輸入框裡，下一題純文字問題也會被送去認圖。
    // 歷史紀錄存的是完整的 request，重新查詢仍會帶著圖
    const { image: _image, ...composer } = request;
    setQuery(composer);
    if (fileInput.current) fileInput.current.value = "";
    setView("ask");
    setSettingsOpen(false);
    setPending(true);
    setError("");
    setActiveEntry(null);
    try {
      let entry: HistoryEntry;
      if (request.image) {
        const figure = await askNewsImage({
          image: request.image, question: request.question,
          topic: request.topic || undefined, asOf: request.date || undefined,
        }, controller.signal);
        if (controller.signal.aborted) return;
        entry = { id: ++sequence.current, query: request, result: figure.answer, figure };
      } else {
        const result = await askNews({
          question: request.question, topic: request.topic || undefined, as_of: request.date || undefined,
          stock_selection: request.selection,
          analog_anchor_event_id: request.anchor,
        }, controller.signal);
        if (controller.signal.aborted) return;
        entry = { id: ++sequence.current, query: request, result };
      }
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
    void submit({ ...query, selection: undefined, anchor: undefined });
  }

  const visibleHistory = history.filter((item) =>
    item.query.question.toLocaleLowerCase().includes(historyQuery.trim().toLocaleLowerCase()));
  // 圖片問答的 /news/ask-image 沒有股票選擇與類例錨點參數，點了只會原樣重問；
  // NewsResult 的選擇按鈕只在這兩個 context 存在時才出現，所以圖片結果直接拿掉
  const result = activeEntry?.figure && activeEntry.result
    ? { ...activeEntry.result, stock_context: null, analog_context: null }
    : activeEntry?.result ?? undefined;

  function onPaste(event: ClipboardEvent<HTMLInputElement>) {
    const file = [...event.clipboardData.files].find((item) => item.type.startsWith("image/"));
    if (!file) return;
    // 只攔截圖片；純文字照常貼進輸入框
    event.preventDefault();
    setQuery((current) => ({ ...current, image: file, selection: undefined, anchor: undefined }));
  }

  function onPickImage(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0];
    // 清掉 value，同一個檔案移除後才能再選一次
    event.currentTarget.value = "";
    if (file) setQuery((current) => ({ ...current, image: file, selection: undefined, anchor: undefined }));
  }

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
            {/* 圖片查不到或無法判定時沒有 answer，只看 result 會讓歡迎畫面蓋住訊息 */}
            {!activeEntry && !pending && !error && <div className="scan-welcome">
              <div className="scan-logo" aria-hidden="true">AI</div>
              <h1>AI 新聞追蹤</h1>
              <nav className="news-examples" aria-label="範例問題">
                {examples.map((example) => <button className="secondary-action" key={example.label}
                  type="button" onClick={() => void submit(example)}>{example.label}</button>)}
              </nav>
            </div>}
            {pending && <p className="result-panel" role="status">正在查詢新聞證據…</p>}
            {error && <p className="upgrade-error" role="alert">
              {error} <button type="button" className="secondary-action" onClick={() => void submit(lastRequest.current)}>重試</button>
            </p>}
            {activeEntry?.figure && <FigureResult figure={activeEntry.figure} />}
            {result && activeEntry && <NewsResult result={result}
              onSelect={(selection) => void submit({ ...activeEntry.query, selection })}
              onAnchor={(anchor) => void submit({ ...activeEntry.query, anchor })} />}
          </div>
          <form className="scan-composer news-composer" onSubmit={onSubmit}>
            <WorkspaceIcon name="scan" />
            <input ref={input} aria-label="想查什麼？" placeholder="輸入想查的新聞或股價問題…"
              value={query.question} maxLength={500} onPaste={onPaste}
              onChange={(event) => setQuery({
                ...query, question: event.target.value, selection: undefined, anchor: undefined,
              })} />
            {query.image && <span className="news-attachment">
              <span title={query.image.name}>{query.image.name}</span>
              <button type="button" aria-label="移除截圖" title="移除截圖"
                onClick={() => setQuery(({ image: _image, ...rest }) => rest)}>×</button>
            </span>}
            <input ref={fileInput} type="file" accept="image/*" hidden onChange={onPickImage} />
            <button type="button" className="secondary-action" onClick={() => fileInput.current?.click()}>
              上傳截圖
            </button>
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
