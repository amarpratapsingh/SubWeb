import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent as ReactWheelEvent,
} from "react";
import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  type Simulation,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from "d3-force";
import { ExternalLink, Maximize2, Minus, Plus, RotateCcw } from "lucide-react";
import type { GraphLink, GraphNode, VideoNode } from "../types";

interface SimNode extends SimulationNodeDatum {
  id: string;
  data: GraphNode;
  x: number;
  y: number;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  type: "search" | "video";
  weight: number;
  strength: number;
}

interface GraphCanvasProps {
  nodes: GraphNode[];
  links: GraphLink[];
  activeQuery: string;
  loading: boolean;
  onSearch: (query: string) => void;
  onFullscreenVideo: (video: VideoNode) => void;
}

const MIN_ZOOM = 0.35;
const MAX_ZOOM = 2.2;

export function GraphCanvas({
  nodes,
  links,
  activeQuery,
  loading,
  onSearch,
  onFullscreenVideo,
}: GraphCanvasProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const simRef = useRef<Simulation<SimNode, SimLink> | null>(null);
  const simNodesRef = useRef<SimNode[]>([]);
  const simLinksRef = useRef<SimLink[]>([]);

  const [, setTick] = useState(0);
  const [viewport, setViewport] = useState({ width: window.innerWidth, height: window.innerHeight });
  const [transform, setTransform] = useState({ x: 0, y: 0, scale: 1 });
  const [editing, setEditing] = useState(false);
  const [draftQuery, setDraftQuery] = useState(activeQuery);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [panning, setPanning] = useState(false);

  const panStateRef = useRef<{ startX: number; startY: number; originX: number; originY: number } | null>(
    null,
  );
  const dragStateRef = useRef<{
    node: SimNode;
    pointerId: number;
    startClientX: number;
    startClientY: number;
    startX: number;
    startY: number;
    moved: boolean;
  } | null>(null);
  const suppressClickIdRef = useRef<string | null>(null);

  useEffect(() => {
    setDraftQuery(activeQuery);
  }, [activeQuery]);

  useEffect(() => {
    const onResize = () => {
      setViewport({ width: window.innerWidth, height: window.innerHeight });
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  // Press "/" anywhere to focus the center SEARCH node
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inField =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable);
      if (e.key === "/" && !inField) {
        e.preventDefault();
        setEditing(true);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (editing) {
      requestAnimationFrame(() => {
        inputRef.current?.focus();
        inputRef.current?.select();
      });
    }
  }, [editing]);

  // Rebuild force simulation when graph data updates
  useEffect(() => {
    const previousPositions = new Map<string, { x: number; y: number }>();
    for (const prev of simNodesRef.current) {
      previousPositions.set(prev.id, { x: prev.x, y: prev.y });
    }

    const simNodes: SimNode[] = nodes.map((node, index) => {
      if (node.type === "search") {
        return { id: node.id, data: node, x: 0, y: 0, fx: 0, fy: 0 };
      }
      const prev = previousPositions.get(node.id);
      if (prev) {
        return { id: node.id, data: node, x: prev.x, y: prev.y };
      }
      const angle = (index / Math.max(1, nodes.length - 1)) * Math.PI * 2;
      const radius = 230 + (1 - node.relevance) * 90;
      return {
        id: node.id,
        data: node,
        x: Math.cos(angle) * radius,
        y: Math.sin(angle) * radius,
      };
    });

    const nodeById = new Map(simNodes.map((n) => [n.id, n]));
    const simLinks: SimLink[] = links
      .filter((l) => nodeById.has(l.source) && nodeById.has(l.target))
      .map((l) => ({
        source: nodeById.get(l.source)!,
        target: nodeById.get(l.target)!,
        type: l.type,
        weight: l.weight,
        strength: l.strength,
      }));

    simNodesRef.current = simNodes;
    simLinksRef.current = simLinks;

    simRef.current?.stop();
    const sim = forceSimulation<SimNode>(simNodes)
      .force(
        "link",
        forceLink<SimNode, SimLink>(simLinks)
          .id((d) => d.id)
          .distance((l) => {
            if (l.type === "search") {
              // Higher relevance = closer to the SEARCH center circle
              return 210 + (1 - l.strength) * 160;
            }
            // Similar videos pull slightly closer together
            return 250 + (1 - l.strength) * 120;
          })
          .strength((l) => (l.type === "search" ? 0.45 : 0.25)),
      )
      .force("charge", forceManyBody<SimNode>().strength(-680))
      .force(
        "collide",
        forceCollide<SimNode>()
          .radius((d) => (d.data.type === "search" ? 96 : 126))
          .iterations(3),
      )
      .alphaDecay(0.035)
      .on("tick", () => {
        setTick((t) => t + 1);
      });

    simRef.current = sim;
    setTick((t) => t + 1);

    return () => {
      sim.stop();
    };
  }, [nodes, links]);

  const neighborIds = useMemo(() => {
    if (!hoveredId) return null;
    const set = new Set<string>([hoveredId]);
    for (const l of simLinksRef.current) {
      const s = (l.source as SimNode).id;
      const t = (l.target as SimNode).id;
      if (s === hoveredId) set.add(t);
      if (t === hoveredId) set.add(s);
    }
    return set;
  }, [hoveredId, links]);

  const centerX = viewport.width / 2 + transform.x;
  const centerY = viewport.height / 2 + transform.y;

  const handleWheel = useCallback((e: ReactWheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.1 : 0.91;
    setTransform((prev) => {
      const nextScale = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      const mx = e.clientX - window.innerWidth / 2;
      const my = e.clientY - window.innerHeight / 2;
      return {
        scale: nextScale,
        x: mx - (mx - prev.x) * ratio,
        y: my - (my - prev.y) * ratio,
      };
    });
  }, []);

  const handleCanvasPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.target !== rootRef.current) return;
    setPanning(true);
    panStateRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      originX: transform.x,
      originY: transform.y,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (drag) {
      const dx = (e.clientX - drag.startClientX) / transform.scale;
      const dy = (e.clientY - drag.startClientY) / transform.scale;
      if (!drag.moved && Math.hypot(dx, dy) > 6) {
        drag.moved = true;
        setDraggingId(drag.node.id);
        try {
          rootRef.current?.setPointerCapture(drag.pointerId);
        } catch {
          // Ignore if pointer already released
        }
      }
      if (!drag.moved) return;
      drag.node.fx = drag.startX + dx;
      drag.node.fy = drag.startY + dy;
      simRef.current?.alphaTarget(0.25).restart();
      setTick((t) => t + 1);
      return;
    }
    const pan = panStateRef.current;
    if (pan) {
      setTransform((prev) => ({
        ...prev,
        x: pan.originX + (e.clientX - pan.startX),
        y: pan.originY + (e.clientY - pan.startY),
      }));
    }
  };

  const handlePointerUp = () => {
    const drag = dragStateRef.current;
    if (drag) {
      if (drag.moved) {
        suppressClickIdRef.current = drag.node.id;
      }
      drag.node.fx = null;
      drag.node.fy = null;
      simRef.current?.alphaTarget(0);
      dragStateRef.current = null;
      setDraggingId(null);
    }
    if (panStateRef.current) {
      panStateRef.current = null;
      setPanning(false);
    }
  };

  const startNodeDrag = (node: SimNode) => (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    if ((e.target as HTMLElement).closest(".node-fullscreen-btn")) return;
    e.stopPropagation();
    suppressClickIdRef.current = null;
    dragStateRef.current = {
      node,
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startX: node.x,
      startY: node.y,
      moved: false,
    };
  };

  const handleLinkClick = (nodeId: string) => (e: ReactMouseEvent<HTMLAnchorElement>) => {
    if (suppressClickIdRef.current === nodeId) {
      e.preventDefault();
      suppressClickIdRef.current = null;
    }
  };

  const submitSearch = () => {
    const q = draftQuery.trim();
    setEditing(false);
    onSearch(q);
  };

  const zoomBy = (factor: number) => {
    setTransform((prev) => ({
      ...prev,
      scale: Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, prev.scale * factor)),
    }));
  };

  const resetView = () => {
    setTransform({ x: 0, y: 0, scale: 1 });
  };

  return (
    <div
      ref={rootRef}
      className={`canvas-root${panning ? " panning" : ""}`}
      onWheel={handleWheel}
      onPointerDown={handleCanvasPointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    >
      {/* Crisp SVG edges layer */}
      <svg className="graph-svg" width={viewport.width} height={viewport.height}>
        <g transform={`translate(${centerX}, ${centerY}) scale(${transform.scale})`}>
          {simLinksRef.current.map((link, idx) => {
            const s = link.source as SimNode;
            const t = link.target as SimNode;
            const isHighlighted =
              hoveredId !== null && (s.id === hoveredId || t.id === hoveredId);
            const isDimmed = hoveredId !== null && !isHighlighted;
            const stroke =
              link.type === "search"
                ? isHighlighted
                  ? "rgba(255,255,255,0.92)"
                  : "rgba(255,255,255,0.44)"
                : isHighlighted
                  ? "rgba(255,255,255,0.85)"
                  : "rgba(255,255,255,0.28)";
            return (
              <line
                key={`${s.id}-${t.id}-${idx}`}
                x1={s.x}
                y1={s.y}
                x2={t.x}
                y2={t.y}
                stroke={stroke}
                strokeWidth={
                  link.type === "search"
                    ? isHighlighted
                      ? 2.2
                      : 1.5
                    : isHighlighted
                      ? 1.9
                      : 1.25
                }
                strokeOpacity={isDimmed ? 0.14 : 1}
              />
            );
          })}
        </g>
      </svg>

      {/* Positioned nodes layer */}
      <div
        className="nodes-layer"
        style={{
          transform: `translate(${centerX}px, ${centerY}px) scale(${transform.scale})`,
        }}
      >
        {simNodesRef.current.map((simNode) => {
          const { data } = simNode;
          if (data.type === "search") {
            return (
              <div
                key={data.id}
                className={`search-node${editing ? " editing" : ""}`}
                style={{ left: `${simNode.x}px`, top: `${simNode.y}px` }}
                onClick={(e) => {
                  e.stopPropagation();
                  setEditing(true);
                }}
                onPointerDown={(e) => e.stopPropagation()}
                role="button"
                tabIndex={0}
                aria-label="Search your YouTube subscriptions"
                onKeyDown={(e) => {
                  if (!editing && (e.key === "Enter" || e.key === " ")) {
                    e.preventDefault();
                    setEditing(true);
                  }
                }}
              >
                {editing ? (
                  <input
                    ref={inputRef}
                    className="search-node-input"
                    value={draftQuery}
                    placeholder="SEARCH"
                    onChange={(e) => setDraftQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        submitSearch();
                      } else if (e.key === "Escape") {
                        setDraftQuery(activeQuery);
                        setEditing(false);
                      }
                    }}
                    onBlur={submitSearch}
                  />
                ) : (
                  <span
                    className={`search-node-label${activeQuery ? " has-query" : ""}`}
                  >
                    {loading ? "..." : activeQuery || "SEARCH"}
                  </span>
                )}
              </div>
            );
          }

          const isDimmed = neighborIds !== null && !neighborIds.has(data.id);
          const isHovered = hoveredId === data.id;

          return (
            <div
              key={data.id}
              className={`video-node${isDimmed ? " dimmed" : ""}${isHovered ? " active" : ""}${draggingId === data.id ? " dragging" : ""}`}
              style={{ left: `${simNode.x}px`, top: `${simNode.y}px` }}
              onPointerDown={startNodeDrag(simNode)}
              onPointerEnter={() => setHoveredId(data.id)}
              onPointerLeave={() => setHoveredId((prev) => (prev === data.id ? null : prev))}
            >
              {/* Fullscreen button in top-right corner */}
              <button
                type="button"
                className="node-fullscreen-btn"
                title="Fullscreen in browser"
                aria-label={`Fullscreen ${data.title}`}
                onClick={(e) => {
                  e.stopPropagation();
                  e.preventDefault();
                  onFullscreenVideo(data);
                }}
              >
                <Maximize2 size={13} />
              </button>

              {/* Thumbnail linked directly to YouTube video page */}
              <a
                className="video-link"
                href={data.watchUrl}
                target="_blank"
                rel="noopener noreferrer"
                draggable={false}
                onClick={handleLinkClick(data.id)}
                title={data.title}
              >
                <img
                  className="video-thumb"
                  src={data.thumbnailUrl}
                  alt={data.title}
                  loading="lazy"
                  draggable={false}
                />
                <span className="node-yt-badge">
                  <ExternalLink size={10} />
                  YouTube
                </span>
              </a>
            </div>
          );
        })}
      </div>

      {/* Minimal bottom-right zoom controls */}
      <div className="canvas-controls">
        <button
          type="button"
          className="icon-btn"
          onClick={() => zoomBy(1.18)}
          aria-label="Zoom in"
          title="Zoom in"
        >
          <Plus size={15} />
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={() => zoomBy(0.84)}
          aria-label="Zoom out"
          title="Zoom out"
        >
          <Minus size={15} />
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={resetView}
          aria-label="Reset view"
          title="Reset view"
        >
          <RotateCcw size={14} />
        </button>
      </div>

      {!activeQuery && (
        <div className="empty-hint">Click SEARCH (or press /) to map your subscriptions</div>
      )}
    </div>
  );
}
