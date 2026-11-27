import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import { askNews } from "../api";
import type { NewsAskResponse, NewsSource, NewsTopic } from "../api";

const examples = [
  { label: "黃仁勳離任與復職", question: "黃仁勳何時離任、何時復職？", topic: "global_ai", date: "" },
  { label: "11 月 20 日的代理 CEO", question: "誰代理 NVIDIA CEO？", topic: "global_ai", date: "2026-11-20" },
  { label: "Vera Rubin 台灣供應鏈", question: "Vera Rubin 涉及哪些台廠？", topic: "taiwan_supply_chain", date: "" },
] as const;

const sourceKinds: Record<NewsSource["source_kind"], string> = {
  filing: "監管申報", company: "公司公告", media: "媒體報導",
};
const confirmation: Record<NewsSource["claim_status"], string> = {
  confirmed: "已確認", reported: "媒體報導", unconfirmed: "待確認",
};

export function NewsAsk() {
  const [question, setQuestion] = useState("");
  const [topic, setTopic] = useState<NewsTopic | "">("");
  const [date, setDate] = useState("");
  const [result, setResult] = useState<NewsAskResponse | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const active = useRef<AbortController | null>(null);

  useEffect(() => () => active.current?.abort(), []);

  async function submit(nextQuestion: string, nextTopic: NewsTopic | "", nextDate: string) {
    if (!nextQuestion.trim()) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setPending(true);
    setError("");
    setResult(null);
    try {
      const response = await askNews({
        question: nextQuestion.trim(), topic: nextTopic || undefined, as_of: nextDate || undefined,
      }, controller.signal);
      if (!controller.signal.aborted) setResult(response);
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
    void submit(question, topic, date);
  }

  const byId = new Map(result?.sources.map((source, index) => [source.id, index + 1]));
  const links = (ids: string[]) => ids.map((id) => {
    const number = byId.get(id);
    return number === undefined ? null : (
      <a className="news-cite" key={id} href={`#news-source-${number}`} aria-label={`來源 ${number}`}>
        {number}
      </a>
    );
  });

  return (
    <main className="news-shell">
      <header className="news-heading">
        <h1>AI 新聞追蹤</h1>
        <p>查詢台灣 AI 供應鏈與全球 AI 事件，依日期回看已公開的消息。</p>
      </header>
      <form className="news-form" onSubmit={onSubmit}>
        <label className="news-question">
          <span>想查什麼？</span>
          <textarea value={question} onChange={(event) => setQuestion(event.target.value)}
            placeholder="例如：黃仁勳何時離任、何時復職？" rows={2} maxLength={500} required />
        </label>
        <div className="news-controls">
          <label>主題<select value={topic} onChange={(event) => setTopic(event.target.value as NewsTopic | "")}>
            <option value="">全部新聞</option><option value="taiwan_supply_chain">台灣 AI 供應鏈</option>
            <option value="global_ai">全球 AI 新聞</option>
          </select></label>
          <label>截至日期<input type="date" value={date} onChange={(event) => setDate(event.target.value)} /></label>
          <button className="news-primary" type="submit" disabled={!question.trim()}>查詢</button>
        </div>
      </form>
      <nav className="news-examples" aria-label="範例問題">
        {examples.map((example) => (
          <button key={example.label} type="button" onClick={() => {
            setQuestion(example.question);
            setTopic(example.topic);
            setDate(example.date);
            void submit(example.question, example.topic, example.date);
          }}>{example.label}</button>
        ))}
      </nav>
      <section className="news-result" aria-live="polite" aria-busy={pending}>
        {pending && <p role="status">正在查詢新聞證據…</p>}
        {error && <p role="alert">{error} <button type="button" onClick={() => void submit(question, topic, date)}>重試</button></p>}
        {result && <>
          <p className="news-mode">
            {result.retrieval_mode === "hybrid" ? "混合檢索" : "全文搜尋"} · {result.answer_mode === "generated" ? "模型回答" : "本機證據"}
          </p>
          {result.status === "insufficient" ? <p>目前收錄的資料不足以回答這個問題。</p> : <>
            <h2>{result.answer_mode === "generated" ? "回答" : "相關證據"}</h2>
            <ul>{result.statements.map((item, index) => (
              <li key={index}>{item.text} {links(item.source_ids)}</li>
            ))}</ul>
            <h2>事件時間軸</h2>
            <ol className="news-timeline">{result.timeline.map((item, index) => (
              <li key={index}>
                <strong>{item.event_date ?? "事件日期未確認"}{item.stage ? ` · ${item.stage}` : ""}</strong>
                <p>{item.text} {links(item.source_ids)}</p>
              </li>
            ))}</ol>
            <h2>來源</h2>
            <ol className="news-sources">{result.sources.map((source, index) => (
              <li key={source.id} id={`news-source-${index + 1}`}>
                <a href={source.url} target="_blank" rel="noreferrer">{source.title}</a>
                <small>{source.publisher} · {sourceKinds[source.source_kind]} · {confirmation[source.claim_status]} · 發布 {source.published_at.slice(0, 10)}</small>
              </li>
            ))}</ol>
          </>}
        </>}
      </section>
    </main>
  );
}
