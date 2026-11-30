export const HELP_ORIGIN_KEY = "track2-help-origin-v2";
export const STAGES = [
  { key: "sql", label: "Collect", detail: "Get images and labels", path: "/track2/sql", result: "Labelled files in your selected S3 folder" },
  { key: "data", label: "Prepare", detail: "Choose data and classes", path: "/track2/data-preparation", result: "A checked dataset, ready for a training run" },
  { key: "training", label: "Train", detail: "Run saved variants", path: "/track2/multi-auto-training", result: "Trained model versions and a recorded run" },
  { key: "metrics", label: "Review", detail: "Check and compare scores", path: "/track2/metrics", result: "A model choice supported by the available results" },
  { key: "export", label: "Export", detail: "Package selected models", path: "/track2/metrics", result: "A downloaded package or a verified S3 export" },
] as const;

export function topicForPath(path: string): string | null {
  const topics: Record<string, string> = {
    "/track2/sql": "sql", "/track2/data-preparation": "data",
    "/track2/multi-auto-training": "training", "/track2/models": "training",
    "/track2/metrics": "metrics", "/track2/export": "export",
    "/track2/scheduled": "schedules", "/track2/notifications": "notifications",
    "/track2/pt-view": "notifications",
  };
  return topics[path.replace(/\/$/, "")] ?? null;
}

export function readHelpOrigin(): string {
  try { return sessionStorage.getItem(HELP_ORIGIN_KEY) || ""; } catch { return ""; }
}

export function rememberHelpOrigin(path: string) {
  if (!topicForPath(path)) return;
  try { sessionStorage.setItem(HELP_ORIGIN_KEY, path); } catch { /* Optional browser convenience. */ }
}
