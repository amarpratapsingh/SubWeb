import type { SearchResponse, StatusResponse } from "./types";

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: string };
      if (data.detail) message = data.detail;
    } catch {
      // Ignore JSON parse errors on error responses
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchStatus(): Promise<StatusResponse> {
  return parseJson<StatusResponse>(await fetch("/api/status"));
}

export async function searchGraph(
  query: string,
  topK: number,
  threshold: number,
): Promise<SearchResponse> {
  const params = new URLSearchParams({
    q: query,
    top_k: String(topK),
    threshold: String(threshold),
  });
  return parseJson<SearchResponse>(await fetch(`/api/search?${params.toString()}`));
}

export async function getAuthLoginUrl(): Promise<string> {
  const data = await parseJson<{ authUrl: string }>(await fetch("/api/auth/login"));
  return data.authUrl;
}

export async function disconnectAuth(): Promise<void> {
  await parseJson<{ connected: boolean }>(
    await fetch("/api/auth/disconnect", { method: "POST" }),
  );
}

export async function triggerSync(force = false): Promise<void> {
  await parseJson<Record<string, unknown>>(
    await fetch(`/api/sync?force=${force ? "true" : "false"}`, { method: "POST" }),
  );
}
