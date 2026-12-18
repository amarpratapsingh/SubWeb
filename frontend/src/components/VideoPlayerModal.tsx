import { useEffect, useRef } from "react";
import { ExternalLink, Maximize2, X } from "lucide-react";
import type { VideoNode } from "../types";

interface VideoPlayerModalProps {
  video: VideoNode | null;
  onClose: () => void;
}

export function VideoPlayerModal({ video, onClose }: VideoPlayerModalProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!video) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [video, onClose]);

  if (!video) return null;

  const toggleBrowserFullscreen = async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else if (containerRef.current) {
        await containerRef.current.requestFullscreen();
      }
    } catch {
      // Fallback: modal already occupies full viewport
    }
  };

  return (
    <div
      ref={containerRef}
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={video.title || "Video player"}
    >
      <div className="modal-topbar">
        <a
          className="btn-secondary"
          href={video.watchUrl}
          target="_blank"
          rel="noopener noreferrer"
          title="Open on YouTube"
        >
          <ExternalLink size={14} />
          YouTube
        </a>
        <button
          type="button"
          className="icon-btn"
          onClick={toggleBrowserFullscreen}
          title="Toggle browser fullscreen"
          aria-label="Toggle browser fullscreen"
        >
          <Maximize2 size={15} />
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={onClose}
          title="Close player (Esc)"
          aria-label="Close player"
        >
          <X size={16} />
        </button>
      </div>
      <div className="modal-frame-wrap">
        <iframe
          className="modal-iframe"
          src={video.embedUrl}
          title={video.title || video.videoId}
          allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen"
          allowFullScreen
        />
      </div>
    </div>
  );
}
