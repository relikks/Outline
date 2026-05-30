import env from "@server/env";
import Logger from "@server/logging/Logger";
import Team from "@server/models/Team";
import User from "@server/models/User";
import type {
  SearchOptions,
  SearchResponse,
} from "@server/utils/BaseSearchProvider";
import PostgresSearchProvider from "../../search-postgres/server/PostgresSearchProvider";

/**
 * The shape of a single result returned by the external semantic search
 * service (the docs-search sidecar `/search` endpoint).
 */
interface SemanticHit {
  /** The Outline document id. */
  id: string;
  /** Cosine similarity score in the range 0..1. */
  score: number;
}

/**
 * Hybrid search provider.
 *
 * Extends the PostgreSQL provider so it inherits full-text ranking, ACL
 * enforcement (`buildWhere`), snippet/context generation and the no-op
 * index/remove/updateMetadata methods. On top of that it queries an external
 * semantic search service and fuses the two rankings with Reciprocal Rank
 * Fusion (RRF).
 *
 * Permissions: the semantic service has no permission model, so its document
 * ids are only ever used to RE-RANK the set of documents the user is already
 * allowed to see (the result of the inherited Postgres query). A document the
 * user cannot access can never appear, regardless of semantic score.
 *
 * Degradation: if the semantic service is unreachable, errors, or the feature
 * is disabled, the provider transparently falls back to plain Postgres
 * full-text search.
 */
export default class HybridSearchProvider extends PostgresSearchProvider {
  id = "hybrid";

  /**
   * RRF constant. Dampens the influence of very high ranks; 60 is the value
   * from the original RRF paper and a common default.
   */
  private static readonly RRF_K = 60;

  /**
   * How many semantic candidates to request. Wider than the page size so the
   * fusion has material to re-order the ACL'd page with.
   */
  private static readonly SEMANTIC_CANDIDATES = 50;

  /**
   * Ranking mode, from the `SEARCH_HYBRID_MODE` env var:
   *   - "fusion"   (default): blend full-text and semantic rankings with RRF.
   *   - "semantic": order purely by semantic similarity, still ACL-filtered.
   * Lets us A/B both behaviours at runtime without rebuilding.
   */
  private get mode(): "fusion" | "semantic" {
    return env.SEARCH_HYBRID_MODE === "semantic" ? "semantic" : "fusion";
  }

  /**
   * Fetch ranked document ids from the external semantic search service.
   *
   * @param query - the user's search query.
   * @returns ordered semantic hits (best first), or an empty array on any
   *   failure so the caller falls back to full-text only.
   */
  private async fetchSemantic(query: string): Promise<SemanticHit[]> {
    const baseUrl = env.SEARCH_PROVIDER_API_URL;
    if (!baseUrl) {
      return [];
    }

    try {
      const url = new URL("/search", baseUrl);
      url.searchParams.set("q", query);
      url.searchParams.set(
        "limit",
        String(HybridSearchProvider.SEMANTIC_CANDIDATES)
      );

      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 5000);
      let response: Response;
      try {
        response = await fetch(url.toString(), {
          headers: { Accept: "application/json" },
          signal: controller.signal,
        });
      } finally {
        clearTimeout(timeout);
      }

      if (!response.ok) {
        Logger.warn(
          `Semantic search returned ${response.status}; falling back to full-text`
        );
        return [];
      }

      const data = (await response.json()) as Array<{
        id?: string;
        score?: number;
      }>;
      return data
        .filter((hit): hit is SemanticHit => typeof hit.id === "string")
        .map((hit) => ({ id: hit.id, score: hit.score ?? 0 }));
    } catch (err) {
      Logger.warn(
        `Semantic search unavailable, falling back to full-text: ${
          (err as Error).message
        }`
      );
      return [];
    }
  }

  /**
   * Fuse the full-text result ordering with the semantic ordering using
   * Reciprocal Rank Fusion, restricted to documents in the full-text (ACL'd)
   * set. Documents are scored by `sum(1 / (k + rank))` across both lists.
   *
   * @param ftIds - document ids from full-text search, in rank order.
   * @param semanticIds - document ids from semantic search, in rank order.
   * @returns the ACL'd document ids re-ordered by fused score.
   */
  private static fuse(ftIds: string[], semanticIds: string[]): string[] {
    const allowed = new Set(ftIds);
    const scores = new Map<string, number>();

    const accumulate = (ids: string[]) => {
      ids.forEach((id, index) => {
        if (!allowed.has(id)) {
          return;
        }
        const contribution = 1 / (HybridSearchProvider.RRF_K + index + 1);
        scores.set(id, (scores.get(id) ?? 0) + contribution);
      });
    };

    accumulate(ftIds);
    accumulate(semanticIds);

    return [...scores.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([id]) => id);
  }

  /**
   * Hybrid full-text + semantic search scoped to a user's accessible documents.
   *
   * @param user - the user performing the search.
   * @param options - search options.
   * @returns fused search results respecting the user's permissions.
   */
  async searchForUser(
    user: User,
    options: SearchOptions = {}
  ): Promise<SearchResponse> {
    const ftResponse = await super.searchForUser(user, options);
    const { query } = options;

    // Without a text query there is nothing semantic to fuse.
    if (!query) {
      return ftResponse;
    }

    const semantic = await this.fetchSemantic(query);

    // Semantic unavailable → plain full-text. (Do NOT early-return on an empty
    // full-text response: semantic search exists precisely to surface documents
    // full-text misses, so we still fuse when ftResponse is empty.)
    if (semantic.length === 0) {
      return ftResponse;
    }

    return this.applyFusion(user, ftResponse, semantic, options);
  }

  /**
   * Hybrid search scoped to a team (used for shared document search).
   *
   * @param team - the team to search within.
   * @param options - search options.
   * @returns fused search results.
   */
  async searchForTeam(
    team: Team,
    options: SearchOptions = {}
  ): Promise<SearchResponse> {
    const ftResponse = await super.searchForTeam(team, options);
    const { query } = options;

    if (!query) {
      return ftResponse;
    }

    const semantic = await this.fetchSemantic(query);
    if (semantic.length === 0) {
      return ftResponse;
    }

    return this.applyFusion(team, ftResponse, semantic, options);
  }

  /**
   * Re-order an already-ACL'd full-text response by fusing it with semantic
   * hits, then hydrate any documents the page was missing because they ranked
   * low in full-text but high semantically.
   *
   * @param model - the user or team the search is scoped to.
   * @param ftResponse - the full-text response (already permission-filtered).
   * @param semantic - semantic hits from the external service.
   * @param options - the original search options (for limit/offset).
   * @returns the fused, permission-safe search response.
   */
  private async applyFusion(
    model: User | Team,
    ftResponse: SearchResponse,
    semantic: SemanticHit[],
    options: SearchOptions
  ): Promise<SearchResponse> {
    const { limit = 15, offset = 0 } = options;

    const ftById = new Map(ftResponse.results.map((r) => [r.document.id, r]));
    const ftIds = ftResponse.results.map((r) => r.document.id);
    const semanticIds = semantic.map((hit) => hit.id);

    // Semantic ids that are NOT in the current full-text page but might still
    // be accessible to the user — verify them through an ACL'd query before
    // they are ever surfaced.
    const extraIds = semanticIds.filter((id) => !ftById.has(id));
    const verifiedExtra = await this.verifyAccessible(model, extraIds);

    const byId = new Map([
      ...ftById,
      ...verifiedExtra.map(
        (r) => [r.document.id, r] as [string, SearchResponse["results"][number]]
      ),
    ]);

    // Decide the result ordering by mode:
    //   - "semantic": follow the semantic ranking exactly, keeping only ACL'd
    //     docs (semanticIds is already in best-first order).
    //   - "fusion": blend full-text and semantic rankings with RRF.
    const orderedIds =
      this.mode === "semantic"
        ? semanticIds.filter((id) => byId.has(id))
        : HybridSearchProvider.fuse(
            [...ftIds, ...verifiedExtra.map((r) => r.document.id)],
            semanticIds
          );

    const orderedResults = orderedIds
      .map((id) => byId.get(id))
      .filter((r): r is SearchResponse["results"][number] => Boolean(r))
      .slice(offset, offset + limit);

    return {
      results: orderedResults,
      // total may now include verified semantic-only docs.
      total: Math.max(ftResponse.total, byId.size),
    };
  }

  /**
   * Verify which of the given document ids the model may actually access, and
   * return them as search-result entries (with context) so they can be fused
   * into the response. Reuses the inherited Postgres ACL by issuing a
   * documentIds-scoped search.
   *
   * @param model - the user or team performing the search.
   * @param ids - candidate document ids from the semantic service.
   * @returns permission-checked result entries (possibly empty).
   */
  private async verifyAccessible(
    model: User | Team,
    ids: string[]
  ): Promise<SearchResponse["results"]> {
    if (ids.length === 0) {
      return [];
    }

    // Re-run the inherited search constrained to the candidate ids but WITHOUT
    // the text query. buildWhere still applies the user's collection/membership
    // ACL (any id the user cannot access is dropped), while omitting the query
    // means we do not also require a full-text match — these documents were
    // surfaced semantically precisely because they don't match textually.
    // Trade-off: semantic-only hits come back without a context snippet.
    const scoped =
      model instanceof User
        ? await super.searchForUser(model, {
            documentIds: ids,
            limit: ids.length,
          })
        : await super.searchForTeam(model, {
            documentIds: ids,
            limit: ids.length,
          });

    return scoped.results;
  }
}
