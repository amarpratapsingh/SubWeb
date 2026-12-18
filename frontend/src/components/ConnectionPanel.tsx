import { RefreshCw, Unplug, Youtube, X } from "lucide-react";
import type { StatusResponse } from "../types";

interface ConnectionPanelProps {
  status: StatusResponse | null;
  backendError: string | null;
  topK: number;
  threshold: number;
  onTopKChange: (value: number) => void;
  onThresholdChange: (value: number) => void;
  onConnect: () => void;
  onDisconnect: () => void;
  onSync: () => void;
  onClose: () => void;
}

function formatTime(iso: string | null): string {
  if (!iso) return "Never";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function ConnectionPanel({
  status,
  backendError,
  topK,
  threshold,
  onTopKChange,
  onThresholdChange,
  onConnect,
  onDisconnect,
  onSync,
  onClose,
}: ConnectionPanelProps) {
  return (
    <div className="panel" role="dialog" aria-label="SubWeb settings">
      <div className="panel-header">
        <span className="panel-title">SubWeb</span>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close panel">
          <X size={14} />
        </button>
      </div>

      <div className="panel-row">
        <span>YouTube</span>
        <strong>{status?.connected ? "Connected" : "Not connected"}</strong>
      </div>
      <div className="panel-row">
        <span>Subscribed channels</span>
        <strong>{status?.stats.channels ?? 0}</strong>
      </div>
      <div className="panel-row">
        <span>Liked videos</span>
        <strong>{status?.stats.liked_videos ?? 0}</strong>
      </div>
      <div className="panel-row">
        <span>Indexed videos</span>
        <strong>
          {status?.stats
            ? status.stats.embedded_videos < status.stats.videos
              ? `${status.stats.embedded_videos} / ${status.stats.videos}`
              : status.stats.embedded_videos
            : 0}
        </strong>
      </div>
      <div className="panel-row">
        <span>Auto-poll</span>
        <strong>{status ? `${Math.round(status.pollIntervalSeconds / 60)}m` : "-"}</strong>
      </div>
      <div className="panel-row">
        <span>Last sync</span>
        <strong>{formatTime(status?.lastSyncAt ?? null)}</strong>
      </div>
      <div className="panel-row">
        <span>ML model</span>
        <strong>{status?.isMlModel ? status.embeddingModel : "Hash fallback"}</strong>
      </div>

      {backendError && <div className="panel-error">{backendError}</div>}

      {status?.redirectUriWarning && (
        <div className="panel-error">{status.redirectUriWarning}</div>
      )}

      {status && !status.hasClientSecrets && (
        <div className="panel-note">
          Drop your Google OAuth <code>client_secrets.json</code> at{" "}
          <code>{status.clientSecretsPath}</code> to auto-sync new YouTube subscriptions.
        </div>
      )}

      {status && !status.isMlModel && (
        <div className="panel-note">
          Running lightweight local fallback. Install open-source ML embeddings with{" "}
          <code>uv sync --extra ml</code> (or <code>--extra fastembed</code>).
        </div>
      )}

      {status?.lastError && <div className="panel-error">{status.lastError}</div>}

      <div className="slider-group">
        <div className="panel-row">
          <span>Videos shown</span>
          <strong>{topK}</strong>
        </div>
        <input
          type="range"
          min={3}
          max={24}
          step={1}
          value={topK}
          onChange={(e) => onTopKChange(Number(e.target.value))}
        />
      </div>

      <div className="slider-group">
        <div className="panel-row">
          <span>Link threshold</span>
          <strong>{threshold.toFixed(2)}</strong>
        </div>
        <input
          type="range"
          min={0.1}
          max={0.85}
          step={0.05}
          value={threshold}
          onChange={(e) => onThresholdChange(Number(e.target.value))}
        />
      </div>

      {status?.connected ? (
        <div className="panel-actions">
          <button
            type="button"
            className="btn-primary"
            onClick={onSync}
            disabled={status.syncing}
          >
            <RefreshCw size={13} />
            {status.syncing ? "Syncing..." : "Sync now"}
          </button>
          <button type="button" className="btn-secondary" onClick={onDisconnect}>
            <Unplug size={13} />
            Disconnect
          </button>
        </div>
      ) : (
        <button
          type="button"
          className="btn-primary"
          onClick={onConnect}
          disabled={!status?.hasClientSecrets}
        >
          <Youtube size={14} />
          Connect YouTube
        </button>
      )}
    </div>
  );
}
