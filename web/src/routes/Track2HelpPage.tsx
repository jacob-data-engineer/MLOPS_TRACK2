import { ExternalLink, HelpCircle, ArrowRight, CheckCircle2 } from "lucide-react";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { HelpDocsTab } from "../components/HelpDocsTab";
import topicData from "../lib/helpWalkthroughs.json";
import { STAGES, readHelpOrigin, topicForPath } from "../lib/helpJourney";

type Article = { id: string; title: string; intro: string; visual: string | null; steps: string[]; sections: [string, string][]; table: [string[], string[][]] | null; note: string | null };
type Topic = { key: string; label: string; stage: number | null; title: string; summary: string; articles: Article[] };
const topics = topicData as Topic[];
const TICKS_KEY = "track2-help-checklist-v2";
function readTicks(): Record<string, boolean> {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(TICKS_KEY) || "{}");
    return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, boolean> : {};
  } catch { return {}; }
}

function ArticleCard({ article, open }: { article: Article; open: boolean }) {
  const [ticks, setTicks] = useState(readTicks);
  const [expanded, setExpanded] = useState(open);
  function update(index?: number) {
    const next = { ...readTicks(), ...Object.fromEntries(Object.entries(ticks).filter(([key]) => key.startsWith(`${article.id}.`))) };
    if (index === undefined) article.steps.forEach((_, i) => delete next[`${article.id}.${i}`]);
    else next[`${article.id}.${index}`] = !next[`${article.id}.${index}`];
    setTicks(next);
    try { localStorage.setItem(TICKS_KEY, JSON.stringify(next)); } catch { /* Still usable without storage. */ }
  }
  const done = article.steps.filter((_, i) => ticks[`${article.id}.${i}`] === true).length;
  return <details open={expanded} onToggle={event => setExpanded(event.currentTarget.open)} className="rounded-md border border-hairline bg-surface">
    <summary className="cursor-pointer p-4 text-base font-semibold text-ink">{article.title}</summary>
    {expanded && <div className="space-y-4 px-4 pb-5">
      <p className="max-w-4xl text-sm leading-relaxed text-ink-secondary">{article.intro}</p>
      {article.visual && <figure className="max-w-5xl overflow-hidden rounded border border-hairline bg-white">
        <img src={`/guides/illustrations/${article.visual}.png`} alt={`Workflow illustration: ${article.title}`} className="block h-auto w-full" loading="lazy" />
        <figcaption className="flex flex-wrap justify-between gap-2 px-3 py-2 text-xs text-ink-muted"><span>Illustration with example values. Your files, counts and results may differ.</span><a href={`/guides/illustrations/${article.visual}.png`} target="_blank" rel="noreferrer" className="underline">Open full-size diagram</a></figcaption>
      </figure>}
      {article.steps.length > 0 && <section aria-label={`${article.title} checklist`}>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-ink-muted">
          <span>{done} of {article.steps.length} checked by you — this is a personal checklist, not job status.</span>
          {done > 0 && <button type="button" onClick={() => update()} className="underline">Reset this checklist</button>}
        </div>
        <ol className="space-y-2">{article.steps.map((step, i) => <li key={step} className="rounded border border-hairline bg-page p-3">
          <label className="flex cursor-pointer items-start gap-3 text-sm leading-relaxed">
            <input type="checkbox" className="mt-1 shrink-0" checked={ticks[`${article.id}.${i}`] === true} onChange={() => update(i)} />
            <span><strong>{i + 1}. </strong>{step}</span>
          </label>
        </li>)}</ol>
      </section>}
      {article.table && <div className="overflow-x-auto"><table className="w-full text-left text-sm">
        <caption className="sr-only">{article.title} reference</caption>
        <thead><tr>{article.table[0].map(header => <th key={header} scope="col" className="border-b border-hairline p-2">{header}</th>)}</tr></thead>
        <tbody>{article.table[1].map((row, i) => <tr key={i}>{row.map((cell, j) => <td key={j} className="border-b border-hairline p-2 align-top leading-relaxed">{cell}</td>)}</tr>)}</tbody>
      </table></div>}
      {article.sections.map(([title, body]) => <section key={title} className="max-w-4xl"><h3 className="mb-1 text-sm font-semibold">{title}</h3><p className="text-sm leading-relaxed text-ink-secondary">{body}</p></section>)}
      {article.note && <p className="max-w-4xl rounded border border-hairline bg-page p-3 text-sm leading-relaxed"><strong>Remember: </strong>{article.note}</p>}
    </div>}
  </details>;
}

export function Track2HelpPage({ popout = false }: { popout?: boolean }) {
  const [params, setParams] = useSearchParams();
  const [origin] = useState(readHelpOrigin);
  const [search, setSearch] = useState("");
  const requested = params.get("tab");
  const fallback = topicForPath(origin) ?? "start";
  const tab = requested === "llm-docs" || topics.some(t => t.key === requested) ? requested! : fallback;
  const topic = topics.find(t => t.key === tab);
  const stage = topic?.stage == null ? null : STAGES[topic.stage];
  const query = search.trim().toLowerCase();
  const results = query ? topics.flatMap(t => t.articles.filter(a => JSON.stringify(a).toLowerCase().includes(query)).map(a => ({ topic: t, article: a }))) : [];
  function select(key: string) { setSearch(""); setParams({ tab: key }); }
  return <div className={popout ? "mx-auto max-w-5xl px-4 py-5" : ""}>
    <header className="mb-5 flex flex-wrap items-start justify-between gap-3">
      <div><h1 className="flex items-center gap-2 text-xl font-semibold"><HelpCircle size={22} />Track2 Help</h1><p className="mt-2 text-sm text-ink-secondary">Choose what you want to do. Follow the steps, check the result, then move to the next stage.</p></div>
      <div className="flex flex-wrap gap-3 text-xs">
        <a className="underline" href="/guides/Track2_User_Guide.docx" download>Download Word guide</a>
        {!popout && <button type="button" className="flex items-center gap-1 underline" onClick={() => window.open(`/track2/help/popout?tab=${encodeURIComponent(tab)}`, "track2-help", "width=900,height=900,menubar=no,toolbar=no")}><ExternalLink size={13} />Open in a window</button>}
      </div>
    </header>

    <section aria-label="Your workflow stage" className="mb-5 rounded-md border border-hairline bg-surface p-4">
      <h2 className="text-base font-semibold">Where you are in the workflow</h2>
      <p className="mt-1 text-xs text-ink-muted">{!requested && topicForPath(origin) ? "Opened from your last Track2 page. " : "The highlighted stage follows the guide you select. "}This map shows the task you are reading about, not whether a server job has finished.</p>
      <ol className="my-4 grid gap-2 sm:grid-cols-5">{STAGES.map((item, i) => <li key={item.key} className="min-w-0">
        <button type="button" onClick={() => select(item.key)} aria-current={stage?.key === item.key ? "step" : undefined} className={`h-full w-full rounded-md border p-3 text-left ${stage?.key === item.key ? "border-accent bg-accent text-white" : "border-hairline bg-page text-ink"}`}>
          <span className="flex items-center justify-between gap-1 font-semibold">{i + 1}. {item.label}{i < 4 && <ArrowRight size={15} className="rotate-90 sm:rotate-0" aria-hidden="true" />}</span>
          <span className="mt-1 block text-xs">{item.detail}</span>
          {stage?.key === item.key && <span className="mt-2 block text-xs font-semibold">You are here in the guide</span>}
        </button>
      </li>)}</ol>
      {stage ? <div className="flex flex-wrap items-center justify-between gap-3 rounded border border-hairline bg-page p-3 text-sm">
        <span className="flex items-center gap-2"><CheckCircle2 size={17} className="shrink-0" /><span><strong>Result to look for: </strong>{stage.result}</span></span>
        <Link className="font-semibold underline" to={stage.path} target={popout ? "_blank" : undefined}>Open {stage.label === "Export" ? "Review & Metrics → export area" : `${stage.label} page`}</Link>
      </div> : <p className="text-sm">Already have labelled images in S3? Start at <button type="button" onClick={() => select("data")} className="font-semibold underline">2. Prepare</button>. Otherwise start at <button type="button" onClick={() => select("sql")} className="font-semibold underline">1. Collect</button>.</p>}
      <p className="mt-3 text-xs text-ink-muted">Save keeps your settings. Pull, Combine data sources, Add to Queue and Export start different actions. Check the result of each action before continuing.</p>
    </section>

    <div className="mb-4"><label htmlFor="help-search" className="mb-1 block text-sm font-semibold">Find help</label><input id="help-search" type="search" value={search} onChange={e => setSearch(e.target.value)} placeholder="Try: baseline, missing labels, weeks, stop, export…" className="w-full rounded border border-hairline bg-surface p-3 text-sm" /></div>
    <nav aria-label="Help topics" className="mb-5 flex flex-wrap gap-2">
      {[...topics.map(t => ({ key: t.key, label: t.label })), { key: "llm-docs", label: "Help assistant documents" }].map(t => <button key={t.key} type="button" aria-pressed={!query && tab === t.key} onClick={() => select(t.key)} className={`rounded border px-3 py-2 text-sm ${!query && tab === t.key ? "border-accent bg-accent text-white" : "border-hairline bg-surface"}`}>{t.label}</button>)}
    </nav>
    {query ? <section aria-label="Help search results" className="space-y-3"><p role="status" className="text-sm">{results.length} matching guides{results.length === 0 ? ". Try a shorter word, such as labels or queue." : ":"}</p>{results.map(({ topic: t, article }) => <div key={article.id}><button type="button" className="mb-1 text-xs underline" onClick={() => select(t.key)}>Open {t.label} topic</button><ArticleCard key={`search-${article.id}`} article={article} open={false} /></div>)}</section>
      : tab === "llm-docs" ? <section><h2 className="mb-2 text-lg font-semibold">Reference documents for the Help assistant</h2><p className="mb-4 text-sm">Upload supporting instructions here. This does not upload a training dataset or start a job. Check the application’s recorded result when asking about a run.</p><HelpDocsTab /></section>
      : topic && <section aria-label={topic.label} key={topic.key}><h2 className="text-lg font-semibold">{topic.title}</h2><p className="mb-4 mt-1 text-sm text-ink-secondary">{topic.summary}</p><div className="space-y-3">{topic.articles.map((a, i) => <ArticleCard key={a.id} article={a} open={i === 0} />)}</div>
        {topic.stage != null && topic.stage < 4 && <button type="button" onClick={() => select(STAGES[topic.stage! + 1].key)} className="mt-5 flex items-center gap-2 rounded border border-hairline bg-surface px-4 py-3 text-sm font-semibold">Next in the guide: {STAGES[topic.stage + 1].label}<ArrowRight size={16} /></button>}
      </section>}
  </div>;
}
