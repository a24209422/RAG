import { useState, type FormEvent } from "react";

import { scanUpgrade, type ScanResponse } from "../api";

const MAX_FILE_BYTES = 256 * 1024;

export function UpgradeScan() {
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ScanResponse | null>(null);
  const [error, setError] = useState("");

  function selectFile(next: File | null) {
    setFile(null);
    setResult(null);
    setError("");
    if (!next) return;
    if (!/\.py$/i.test(next.name)) {
      setError("請選擇 .py 檔。");
    } else if (next.size > MAX_FILE_BYTES) {
      setError("檔案大小上限為 256 KiB。");
    } else {
      setFile(next);
    }
  }

  async function scan(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || busy) return;
    setResult(null);
    setError("");
    setBusy(true);

    try {
      let source: string;
      try {
        source = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      } catch (cause) {
        throw new Error("無法讀取檔案，請確認檔案使用 UTF-8 編碼。", { cause });
      }
      setResult(await scanUpgrade({ filename: file.name, source }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "掃描失敗，請重試。");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="upgrade-scan">
      <h1 className="t-tagline">Pydantic v1 → v2 升級掃描</h1>
      <form className="card upgrade-form" onSubmit={scan}>
        <label htmlFor="upgrade-source">Python 檔案（UTF-8，最多 256 KiB）</label>
        <input
          id="upgrade-source"
          type="file"
          accept=".py"
          disabled={busy}
          onChange={(event) => selectFile(event.target.files?.item(0) ?? null)}
        />
        <button className="btn-utility" type="submit" disabled={!file || busy}>
          {busy ? "掃描中…" : "掃描"}
        </button>
      </form>
      {error && <p className="upgrade-error" role="alert">{error}</p>}
      <div aria-live="polite">
        {result && (result.findings.length ? (
          <ul className="upgrade-findings">
            {result.findings.map((finding, index) => (
              <li className="card" key={index}>
                <strong>{result.filename}:{finding.line}</strong>
                <code>{finding.symbol}</code>
                <span><code>{finding.receiver}</code> 由 <code>{finding.model}</code> 模型建立。</span>
              </li>
            ))}
          </ul>
        ) : <p>未發現此遷移規則的命中</p>)}
      </div>
    </main>
  );
}
