export interface SearchNode {
  id: string;
  type: "search";
  label: string;
}

export interface VideoNode {
  id: string;
  type: "video";
  videoId: string;
  title: string;
  channelTitle: string;
  thumbnailUrl: string;
  publishedAt: string;
  watchUrl: string;
  embedUrl: string;
  score: number;
  relevance: number;
}

export type GraphNode = SearchNode | VideoNode;

export interface GraphLink {
  source: string;
  target: string;
  type: "search" | "video";
  weight: number;
  strength: number;
}

export interface SearchResponse {
  query: string;
  queryNode: SearchNode;
  nodes: GraphNode[];
  links: GraphLink[];
  embeddingModel: string;
  isMlModel: boolean;
}

export interface StatusResponse {
  hasClientSecrets: boolean;
  clientSecretsPath: string;
  redirectUri: string;
  redirectUriWarning: string | null;
  connected: boolean;
  syncing: boolean;
  lastSyncAt: string | null;
  lastSyncResult: Record<string, unknown>;
  lastError: string | null;
  pollIntervalSeconds: number;
  videoRefreshSeconds: number;
  embeddingModel: string;
  embeddingBackend: string;
  isMlModel: boolean;
  stats: {
    channels: number;
    videos: number;
    embedded_videos: number;
    liked_videos: number;
  };
}
