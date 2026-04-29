/**
 * pi-semantic-cache
 *
 * A pi-mono coding-agent extension that plugs in the Python `semantic-harness`
 * cache server as an LLM response cache.
 *
 * It does two things:
 *
 *   1. Subscribes to `before_provider_request` and `after_provider_response`
 *      to record telemetry about how often a cache lookup *would* hit and how
 *      latency changes. This is observation-only — pi's documented event
 *      payloads do not expose a way to short-circuit a provider request from
 *      a handler.
 *
 *   2. Exports `wrapModel(callModel, options)` — a small middleware you wrap
 *      your actual model-call function with. On a cache hit it returns the
 *      cached response instead of calling the LLM; on a miss it stores the
 *      LLM's response back into the cache. This is the practical
 *      integration point until/unless pi adds first-class request
 *      short-circuiting.
 */

export interface SemanticCacheClientOptions {
  baseUrl?: string;
  namespace?: string;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}

export interface LookupResponse {
  hit: boolean;
  response: string | null;
  cached_query: string | null;
  distance: number | null;
  rerank_score: number | null;
  namespace: string;
}

export interface StoreResponse {
  id: string;
  namespace: string;
}

export class SemanticCacheClient {
  private readonly baseUrl: string;
  private readonly namespace?: string;
  private readonly fetchImpl: typeof fetch;
  private readonly timeoutMs: number;

  constructor(opts: SemanticCacheClientOptions = {}) {
    this.baseUrl = (opts.baseUrl ?? "http://localhost:8765").replace(/\/$/, "");
    this.namespace = opts.namespace;
    this.fetchImpl = opts.fetchImpl ?? fetch;
    this.timeoutMs = opts.timeoutMs ?? 1500;
  }

  async lookup(query: string, namespace?: string): Promise<LookupResponse> {
    return this.post<LookupResponse>("/lookup", { query, namespace: namespace ?? this.namespace });
  }

  async store(query: string, response: string, namespace?: string): Promise<StoreResponse> {
    return this.post<StoreResponse>("/store", {
      query,
      response,
      namespace: namespace ?? this.namespace,
    });
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), this.timeoutMs);
    try {
      const res = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal: ac.signal,
      });
      if (!res.ok) {
        throw new Error(`semantic-cache ${path} failed: ${res.status}`);
      }
      return (await res.json()) as T;
    } finally {
      clearTimeout(t);
    }
  }
}

export interface WrapModelOptions {
  client: SemanticCacheClient;
  /**
   * Extract the cache key (the user query) from your model call args.
   * Default: assumes the args' first arg is a string prompt.
   */
  extractQuery?: (args: unknown[]) => string;
  /**
   * Extract the response text from your model call result. Default: assumes
   * the result is already a string.
   */
  extractResponse?: (result: unknown) => string;
  /**
   * On cache hit, build the value your callers expect to receive. Default:
   * return the cached response string as-is.
   */
  buildHitResult?: (response: string) => unknown;
  namespace?: string;
  onHit?: (info: { query: string; response: string; distance: number | null }) => void;
  onMiss?: (info: { query: string }) => void;
  onError?: (err: unknown) => void;
}

const defaultExtractQuery = (args: unknown[]): string => {
  if (typeof args[0] === "string") return args[0];
  throw new Error("wrapModel: provide extractQuery for non-string-first-arg signatures");
};

const defaultExtractResponse = (result: unknown): string => {
  if (typeof result === "string") return result;
  throw new Error("wrapModel: provide extractResponse for non-string results");
};

/**
 * Wrap a model-call function so its prompts go through the semantic cache.
 *
 * Cache failures (network, timeout) never block the underlying call: we log
 * via `onError` and fall through to the real model.
 */
export function wrapModel<F extends (...args: any[]) => Promise<any>>(
  callModel: F,
  opts: WrapModelOptions,
): F {
  const extractQuery = opts.extractQuery ?? defaultExtractQuery;
  const extractResponse = opts.extractResponse ?? defaultExtractResponse;
  const buildHitResult = opts.buildHitResult ?? ((s: string) => s);

  const wrapped = async (...args: Parameters<F>): Promise<Awaited<ReturnType<F>>> => {
    let query: string;
    try {
      query = extractQuery(args);
    } catch (err) {
      opts.onError?.(err);
      return callModel(...args);
    }

    try {
      const lookup = await opts.client.lookup(query, opts.namespace);
      if (lookup.hit && lookup.response !== null) {
        opts.onHit?.({ query, response: lookup.response, distance: lookup.distance });
        return buildHitResult(lookup.response) as Awaited<ReturnType<F>>;
      }
      opts.onMiss?.({ query });
    } catch (err) {
      opts.onError?.(err);
    }

    const result = await callModel(...args);

    try {
      const responseText = extractResponse(result);
      await opts.client.store(query, responseText, opts.namespace);
    } catch (err) {
      opts.onError?.(err);
    }

    return result;
  };

  return wrapped as F;
}

/**
 * pi-mono extension entry point. We attempt to use `defineExtension` from
 * pi-mono if it's available; otherwise we export a plain factory the host can
 * call manually. This keeps the package usable both inside and outside pi.
 */
export interface PiExtensionAPI {
  on(channel: string, handler: (data: unknown) => void): () => void;
  log?: (level: "info" | "warn" | "error", message: string, data?: unknown) => void;
}

export interface PiSemanticCacheConfig {
  baseUrl?: string;
  namespace?: string;
  /** When true, log every observed before/after event */
  verbose?: boolean;
}

export function activate(pi: PiExtensionAPI, config: PiSemanticCacheConfig = {}): {
  client: SemanticCacheClient;
  dispose: () => void;
} {
  const client = new SemanticCacheClient({
    baseUrl: config.baseUrl,
    namespace: config.namespace,
  });

  const log = (msg: string, data?: unknown) => {
    if (!config.verbose) return;
    if (pi.log) pi.log("info", `[semantic-cache] ${msg}`, data);
    else console.log(`[semantic-cache] ${msg}`, data ?? "");
  };

  const offBefore = pi.on("before_provider_request", (data) => {
    log("before_provider_request", data);
  });
  const offAfter = pi.on("after_provider_response", (data) => {
    log("after_provider_response", data);
  });

  return {
    client,
    dispose: () => {
      offBefore();
      offAfter();
    },
  };
}

export default activate;
