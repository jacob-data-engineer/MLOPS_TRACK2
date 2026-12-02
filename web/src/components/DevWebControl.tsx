import { useEffect, useState } from "react";
import { apiGet, apiPost, getTrack2Build } from "../lib/api";

type Status = { state: string; running: boolean };
export function DevWebControl() {
  const [production, setProduction] = useState(false);
  const [status, setStatus] = useState<Status | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    getTrack2Build().then(b => { if (active) setProduction(b.role === "stable"); }).catch(() => {});
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (!production) return;
    let active = true;
    const refresh = () => apiGet<Status>("/track2/environment/dev-web")
      .then(s => { if (active) { setStatus(s); setError(""); } })
      .catch(() => { if (active) { setStatus(null); setError("Dev status unavailable"); } });
    void refresh();
    const timer = window.setInterval(refresh, 15000);
    return () => { active = false; window.clearInterval(timer); };
  }, [production]);
  async function change() {
    if (!status || busy) return;
    const action = status.running ? "stop" : "start";
    if (action === "stop" && !window.confirm("Stop the dev webpage? Dev users will lose access. The production webpage and shared worker will keep running.")) return;
    setBusy(true); setError("");
    try { setStatus(await apiPost<Status>("/track2/environment/dev-web", { action })); }
    catch { setError("Action not confirmed. Check the status before retrying."); }
    finally { setBusy(false); }
  }
  if (!production) return null;
  return <div className="mt-2 border-t border-hairline px-3 pt-3 text-xs">
    <p aria-live="polite">Dev webpage: {busy ? "Updating…" : status ? (status.running ? "Running" : "Stopped") : "Unavailable"}</p>
    <button type="button" disabled={busy || !status} onClick={() => void change()} className="mt-2 rounded border border-hairline px-3 py-2 font-medium disabled:opacity-50">
      {busy ? "Please wait…" : status?.running ? "Stop dev webpage" : "Start dev webpage"}
    </button>
    <p className="mt-1 text-ink-muted">Shared worker stays running.</p>
    {error && <p role="alert" className="mt-1 text-critical">{error}</p>}
  </div>;
}
