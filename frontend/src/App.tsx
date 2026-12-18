import { useCallback, useEffect, useState } from "react";
import {
  disconnectAuth,
  fetchStatus,
  getAuthLoginUrl,
  searchGraph,
  triggerSync,
} from "./api";
import { ConnectionPanel } from "./components/ConnectionPanel";
import { GraphCanvas } from "./components/GraphCanvas";
import { VideoPlayerModal } from "./components/VideoPlayerModal";
import type { GraphLink, GraphNode, StatusResponse, VideoNode } from "./types";

const INITIAL_NODES: GraphNode[] = [
  { id: "__search__", type: "search", label: "SEARCH" },
];

export default function App() {
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [panelOpen, setPanelOpen] = useState(false);
  const [activeQuery, setActiveQuery] = useState("");
  const [nodes, setNodes] = useState<GraphNode[]>(INITIAL_NODES);
  const [links, setLinks] = useState<GraphLink[]>([]);
  const [loading, setLoading] = useState(false);
  const [topK, setTopK] = useState(12);
  const [threshold, setThreshold] = useState(0.35);
  const [fullscreenVideo, setFullscreenVideo] = useState<VideoNode | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await fetchStatus();
      setStatus(next);
      setBackendError(null);
    } catch (err) {
      setBackendError(
        err instanceof Error
          ? `Cannot reach backend on port 8000 (${err.message})`
          : "Cannot reach backend on port 8000",
      );
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    const intervalMs = status?.syncing || panelOpen ? 1000 : 8000;
    const id = window.setInterval(refreshStatus, intervalMs);
    return () => window.clearInterval(id);
  }, [refreshStatus, status?.syncing, panelOpen]);

  const runSearch = useCallback(
    async (query: string, k = topK, th = threshold) => {
      const trimmed = query.trim();
      setActiveQuery(trimmed);
      if (!trimmed) {
        setNodes(INITIAL_NODES);
        setLinks([]);
        return;
      }
      setLoading(true);
      try {
        const res = await searchGraph(trimmed, k, th);
        setNodes(res.nodes);
        setLinks(res.links);
      } catch {
        setNodes([{ id: "__search__", type: "search", label: trimmed }]);
        setLinks([]);
      } finally {
        setLoading(false);
      }
    },
    [topK, threshold],
  );

  // Re-run active query when sliders change
  useEffect(() => {
    if (!activeQuery) return;
    const handle = window.setTimeout(() => {
      void runSearch(activeQuery, topK, threshold);
    }, 180);
    return () => window.clearTimeout(handle);
  }, [topK, threshold, activeQuery, runSearch]);

  const handleConnect = async () => {
    try {
      const url = await getAuthLoginUrl();
      window.location.href = url;
    } catch (err) {
      setStatus((prev) =>
        prev ? { ...prev, lastError: err instanceof Error ? err.message : String(err) } : prev,
      );
    }
  };

  const handleDisconnect = async () => {
    await disconnectAuth();
    await refreshStatus();
  };

  const handleSync = async () => {
    try {
      await triggerSync(false);
      await refreshStatus();
    } catch (err) {
      setStatus((prev) =>
        prev ? { ...prev, lastError: err instanceof Error ? err.message : String(err) } : prev,
      );
    }
  };

  const statusDotClass = status?.syncing
    ? "status-dot syncing"
    : status?.connected
      ? "status-dot connected"
      : "status-dot";

  return (
    <>
      <button
        type="button"
        className="brand-pill"
        onClick={() => setPanelOpen((open) => !open)}
        aria-label="Toggle SubWeb connection panel"
      >
        <span className={statusDotClass} />
        <span>SubWeb</span>
      </button>

      {panelOpen && (
        <ConnectionPanel
          status={status}
          backendError={backendError}
          topK={topK}
          threshold={threshold}
          onTopKChange={setTopK}
          onThresholdChange={setThreshold}
          onConnect={handleConnect}
          onDisconnect={handleDisconnect}
          onSync={handleSync}
          onClose={() => setPanelOpen(false)}
        />
      )}

      <GraphCanvas
        nodes={nodes}
        links={links}
        activeQuery={activeQuery}
        loading={loading}
        onSearch={(q) => void runSearch(q)}
        onFullscreenVideo={setFullscreenVideo}
      />

      <VideoPlayerModal
        video={fullscreenVideo}
        onClose={() => setFullscreenVideo(null)}
      />
    </>
  );
}
