import type { ReturnLeg, StockNewsDetail } from "../api";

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
