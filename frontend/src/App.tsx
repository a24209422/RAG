import { useState } from "react";
import { NewsAsk } from "./components/NewsAsk";
import { StockNewsReaction } from "./components/StockNewsReaction";

export default function App() {
  const [showStocks, setShowStocks] = useState(false);
  return (
    <div className="app-shell">
      <nav className="stock-workspace-nav" aria-label="查詢模式">
        <button type="button" aria-pressed={!showStocks} onClick={() => setShowStocks(false)}>
          新聞問答
        </button>
        <button type="button" aria-pressed={showStocks} onClick={() => setShowStocks(true)}>
          股價反應
        </button>
      </nav>
      <div className="app-news-pane" hidden={showStocks}><NewsAsk /></div>
      {showStocks && <StockNewsReaction />}
    </div>
  );
}
