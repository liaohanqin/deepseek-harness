/**
 * Automation-only Agent Client Protocol server over JSON-RPC stdio.
 *
 * The bridge exposes persistent harness sessions to trusted programmatic
 * clients. It carries standard configuration, MCP mounts, prompt content,
 * committed semantic updates, cancellation, and one-shot permission decisions;
 * presentation and human-interaction features stay with the harness's UI modules.
 *
 * @module @deepseek-ai/dsh-acp
 */

import type { Context } from '@deepseek-ai/cordis'
import { Buffer } from 'node:buffer'
import { randomUUID } from 'node:crypto'
import { realpath } from 'node:fs/promises'
import { isAbsolute, resolve } from 'node:path'
import { Readable, Writable } from 'node:stream'
import Schema from '@deepseek-ai/schemastery'
import { brandString } from '@deepseek-ai/dsh-brand'
import { latestCompletedPrefixBoundary } from '@deepseek-ai/dsh-agent'
import { errorChain } from '@deepseek-ai/dsh-llm'
import {
  agent as createAcpAgentApp,
  methods,
  ndJsonStream,
  PROTOCOL_VERSION,
  RequestError,
  type AgentContext,
  type AuthenticateRequest,
  type CancelNotification,
  type CloseSessionRequest,
  type CloseSessionResponse,
  type ForkSessionRequest,
  type ForkSessionResponse,
  type InitializeRequest,
  type InitializeResponse,
  type ListSessionsRequest,
  type ListSessionsResponse,
  type NewSessionRequest,
  type NewSessionResponse,
  type PromptRequest,
  type PromptResponse,
  type RequestPermissionRequest,
  type ResumeSessionRequest,
  type ResumeSessionResponse,
  type SessionConfigOption,
  type SetSessionConfigOptionRequest,
  type SetSessionConfigOptionResponse,
  type SessionNotification,
  type Stream,
} from '@agentclientprotocol/sdk'
import { buildForkSeed, SessionLogOffset, type SessionHeader, type SessionId } from '@deepseek-ai/dsh-session'
// Side-effect type import: declaration-merges the `commands/change` event observed below.
import type {} from '@deepseek-ai/dsh-commands/types'
import type {} from '@deepseek-ai/dsh-session-persistence'
import type { SessionObservation, SessionQueryErrorCode } from '@deepseek-ai/dsh-session-query'
// Side-effect type import: declaration-merges the approval waterfall answered below.
import type {} from '@deepseek-ai/dsh-user-approval'
// Side-effect type import: declaration-merges the `title` and
// `sessionListMetadata` projection keys the listing reads hints from.
import type {} from '@deepseek-ai/dsh-session-title'
import { supportsAcpImagePrompts } from './content.ts'
import { AcpMcpConfigError } from './mcp.ts'
import { AcpModelConfigError } from './model-control.ts'
import { AcpSession, type SteerRequest, type SteerResponse } from './session.ts'

/**
 * `_session/steering` is the steering extension the Claude, Codex, and pi
 * adapters ship; it is advertised as `_meta.steering.supported` rather than a
 * core capability, so it stays outside the SDK's typed `methods` table.
 */
const STEERING_METHOD = '_session/steering'

/**
 * Validate the extension's raw params inside the handler rather than through a
 * parser: the SDK parses params below its own error mapping, so a throw there
 * would surface as a generic internal error instead of invalid params.
 * @param params - untyped JSON-RPC params.
 * @returns the same value narrowed to the steering request shape.
 */
function requireSteerRequest(params: unknown): SteerRequest {
  if (typeof params !== 'object' || params === null) throw invalidParams('steering params must be an object')
  const { sessionId, prompt } = params as Partial<SteerRequest>
  if (typeof sessionId !== 'string') throw invalidParams('steering requires a sessionId')
  if (!Array.isArray(prompt)) throw invalidParams('steering requires a prompt block array')
  return params as SteerRequest
}

const DEFAULT_SESSION_LIST_PAGE_SIZE = 100

export const name = 'acp'
/** Core services required by the standard automation controls. */
export const inject = ['agents', 'llm', 'sessionPersistence', 'sessionProjections', 'sessions']

/**
 * Whether a thrown value is the optional session-query service's own failure.
 *
 * `dsh-session-query` stays an optional peer so a composition without it loads
 * and reports an unbacked `session/fork` at the call, which forbids a value
 * import for `instanceof`. Every `SessionQueryErrorCode` carries this prefix,
 * so the code alone identifies the failure without loading the package.
 * @param error - the value caught from `observeSession`.
 * @returns whether the value carries a session-query error code.
 */
function isSessionQueryError(error: unknown): error is { code: SessionQueryErrorCode } {
  if (typeof error !== 'object' || error === null || !('code' in error)) return false
  const { code } = error
  return typeof code === 'string' && code.startsWith('SESSION_QUERY_')
}

/** Preserve invalid-parameter detail in the SDK wire error message. */
function invalidParams(detail: string): RequestError {
  return RequestError.invalidParams(undefined, detail)
}

/** Preserve failed-turn detail; plain handler errors become a generic wire internal error. */
function internalError(detail: string): RequestError {
  return RequestError.internalError(undefined, detail)
}

/** Plugin config: the provider/model selection used for each ACP-created agent. */
export interface AcpConfig {
  /** Provider route for created agents. */
  provider?: string
  /** Model name for created agents. */
  model?: string
  /** Maximum summaries returned by one session/list page. */
  sessionListPageSize?: number
  /** Runtime-only transport override; production uses stdio. */
  stream?: Stream
}

export const Config: Schema<AcpConfig> = Schema.object({
  provider: Schema.string(),
  model: Schema.string(),
  sessionListPageSize: Schema.natural().min(1).default(DEFAULT_SESSION_LIST_PAGE_SIZE),
})

/**
 * Mount the automation-only ACP server.
 * @param ctx - Cordis context carrying the agent factory and session events.
 * @param config - Initial provider/model selection and optional test transport.
 */
export function apply(ctx: Context, config: AcpConfig): void {
  // ACP handlers execute outside this plugin's injection scope, so capture the
  // injected service during apply rather than reading it lazily in a callback.
  const persistence = ctx.sessionPersistence
  const projections = ctx.sessionProjections
  const logger = ctx.logger
  const sessionListPageSize = resolveSessionListPageSize(config.sessionListPageSize)
  const sessions = new Map<SessionId, AcpSession>()
  const activating = new Set<SessionId>()
  let closed = false
  let imagePromptEnabled = false

  /**
   * Read one listed Session's zero-I/O projection hints: its title and the time
   * of its latest human prompt.
   *
   * A record bound to the header's lifecycle serves both. A predecessor
   * lifecycle (the log moved on to a newer format since) serves the title
   * alone, so the lower-version read repeats the title selection without the
   * listing metadata it cannot vouch for.
   * @param header - authoritative header of the listed Session.
   * @returns the cached hints; both stay `undefined` when this deployment
   *   holds no usable record for the Session.
   */
  const cachedSessionHints = (header: SessionHeader): { title?: string; lastPromptAt?: number } => {
    const current = projections.getProjectionsFromCache(header, ['title', 'sessionListMetadata'])
      ?? projections.getProjectionsFromCache(header, ['title'], { acceptLowerFormatVersion: true })
    const title = current?.values.title
    const lastPromptAt = current?.values.sessionListMetadata?.lastPromptAt
    return {
      ...typeof title === 'string' && title.length > 0 ? { title } : {},
      ...typeof lastPromptAt === 'number' ? { lastPromptAt } : {},
    }
  }

  /** Return the bridge-owned record for an agent, rejecting same-id impostors. */
  const ownedRecord = (agent: Parameters<AcpSession['owns']>[0]): AcpSession | undefined => {
    const record = sessions.get(agent.session.id)
    return record?.owns(agent) === true ? record : undefined
  }

  const assertOpen = (): void => {
    if (closed) throw internalError('the ACP bridge has been disposed')
  }

  const requireSession = (sessionId: SessionId): AcpSession => {
    const record = sessions.get(sessionId)
    if (record === undefined) throw invalidParams(`unknown session: ${sessionId}`)
    return record
  }

  /**
   * Publish a composed Session for the rest of the bridge's lifetime.
   *
   * Registration happens before options are read, so a failure after that point
   * must retract the record and close the Agent. The caller maps its own
   * creation errors first; this helper owns only the post-composition steps.
   * @param sessionId - identity the bridge registers and the caller returns.
   * @param compose - builds the record; rejects on its own creation failures.
   * @param operation - request name for close and diagnostic detail.
   * @param signal - request cancellation.
   * @returns the activated Session's configuration-option state.
   */
  const activate = async (
    sessionId: SessionId,
    compose: () => Promise<AcpSession>,
    operation: string,
    signal: AbortSignal,
  ): Promise<SessionConfigOption[]> => {
    const record = await compose()
    /* v8 ignore next 4 -- a real stdio close can race an in-flight composition. */
    if (closed) {
      await record.close(`connection closed during ${operation}`)
      throw internalError(`connection closed during ${operation}`)
    }
    sessions.set(sessionId, record)
    try {
      const configOptions = await record.configOptions(signal)
      assertOpen()
      // The attached log writer's flush materializes the Session durably.
      await ctx.sessions.flush(record.agent.session)
      assertOpen()
      record.commandsChanged()
      return configOptions
    } catch (error: unknown) {
      sessions.delete(sessionId)
      await record.close(`${operation} activation failed`)
      throw error
    }
  }

  /** Send one ordered protocol update while containing transport-only failure. */
  const notify = async (notification: SessionNotification): Promise<void> => {
    try {
      await conn.notify(methods.client.session.update, notification)
    /* v8 ignore start -- the ACP SDK contains notification-handler failures; only a transport write failure reaches this guard. */
    } catch (error: unknown) {
      logger.warn(`acp: session/update failed: ${String(error)}`)
    }
    /* v8 ignore stop */
  }

  ctx.on('session/event', (session, event) => {
    const record = sessions.get(session.header.id)
    if (record?.ownsSession(session) === true) record.onSessionEvent(session, event)
  })

  ctx.on('agent/inbox/claimed', ({ agent, message, turn }) => {
    ownedRecord(agent)?.onInboxClaimed(message, turn)
  })

  ctx.on('agent/error', ({ agent, error }) => {
    ownedRecord(agent)?.onAgentError(error)
  })

  ctx.on('agent/status', ({ agent, status }) => {
    ownedRecord(agent)?.onAgentStatus(status)
  })

  ctx.on('llm/adapters-updated', () => {
    for (const record of sessions.values()) record.topologyChanged()
  })

  // A plugin may register or dispose a `/command` after its session already
  // exists, so the advertised catalog is republished on every registry change.
  ctx.on('commands/change', () => {
    for (const record of sessions.values()) record.commandsChanged()
  })

  // Permission requests are a machine policy channel for ACP clients such as
  // dsh-subagent-acp. The bridge offers one-shot choices only and never infers a
  // durable grant from an unknown client response.
  ctx.on('approval/request', (request, next) => {
    const record = ownedRecord(request.agent)
    if (record === undefined || request.callId === undefined) return next()
    const callId = request.callId
    return record.drainUpdates().then(() => {
      const params: RequestPermissionRequest = {
        sessionId: record.agent.session.id,
        toolCall: { toolCallId: callId },
        options: [
          { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
          { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
        ],
      }
      return conn.request(methods.client.session.requestPermission, params)
    }).then(({ outcome }) => {
      if (outcome.outcome === 'cancelled') return 'cancelled'
      return outcome.optionId === 'allow-once' ? 'allowed-once' : 'rejected'
    })
  })

  const implementation = {
    async initialize(_params: InitializeRequest): Promise<InitializeResponse> {
      // Single-version agent: the spec's "same version if supported, else
      // the latest supported" both resolve to this server's one version.
      imagePromptEnabled = await supportsAcpImagePrompts(ctx, config.provider, config.model)
      return {
        protocolVersion: PROTOCOL_VERSION,
        agentInfo: { name: 'deepseek-harness-acp', version: '0.0.1' },
        agentCapabilities: {
          mcpCapabilities: { http: true },
          promptCapabilities: { image: imagePromptEnabled, audio: false, embeddedContext: false },
          sessionCapabilities: { close: {}, fork: {}, list: {}, resume: {} },
        },
        // Steering is an ACP extension, so clients discover it in the
        // response's top-level `_meta` rather than in `agentCapabilities`
        // (agent-shell, Claude and Codex all read it here).
        _meta: { steering: { supported: true } },
        authMethods: [],
      }
    },

    authenticate(_params: AuthenticateRequest): Promise<void> {
      return Promise.resolve()
    },

    async newSession(params: NewSessionRequest, signal: AbortSignal): Promise<NewSessionResponse> {
      assertOpen()
      validateWorkspaceParams(params)
      const sessionId = brandString<SessionId>(randomUUID())
      // No preset composition: the ACP bundle keeps the model-facing rows in
      // the host plane, so this agent reads them from the global layer. A
      // deployment that configures a roster has to join one here first
      // (@deepseek-ai/dsh-agent-preset-registry README, "Composing a child agent").
      const configOptions = await activate(sessionId, async () => {
        try {
          return await AcpSession.create(ctx, {
            sessionId,
            cwd: params.cwd,
            mcpServers: params.mcpServers,
            agentOptions: agentOptions(config),
            signal,
            notify,
          })
        } catch (error: unknown) {
          if (error instanceof AcpMcpConfigError) throw invalidParams(error.message)
          throw error
        }
      }, 'session/new', signal)
      return { sessionId, configOptions }
    },

    async forkSession(params: ForkSessionRequest, signal: AbortSignal): Promise<ForkSessionResponse> {
      assertOpen()
      validateWorkspaceParams(params)
      const sourceId = brandString<SessionId>(params.sessionId)
      const sessionQuery = ctx.get('sessionQuery')
      if (sessionQuery === undefined) throw internalError('session/fork requires a session-query backend')
      let observation: SessionObservation
      try {
        observation = await sessionQuery.observeSession(sourceId, { signal })
      } catch (error: unknown) {
        if (isSessionQueryError(error)) {
          throw invalidParams(`session is not forkable: ${sourceId}`)
        }
        /* v8 ignore next -- the query service reports read failures as SessionQueryError only. */
        throw error
      }
      using source = observation
      if (source.header.origin === 'subagent') {
        throw invalidParams(`session is not forkable: ${sourceId}`)
      }
      if (!await sameDirectory(source.header.cwd, params.cwd)) {
        throw invalidParams(`session cwd does not match: ${params.cwd}`)
      }
      const events = await source.data.readEvents()
      const boundary = latestCompletedPrefixBoundary(events)
      if (boundary === undefined) {
        throw invalidParams(`session "${sourceId}" has no completed turn to fork from`)
      }
      const seed = buildForkSeed(events, boundary)
      // A cold read may append in-memory repairs past the stored log, so the
      // shared prefix must stop at what the backend actually persisted.
      const endSeq = SessionLogOffset(Math.min(boundary + 1, source.persistedEventCount ?? boundary + 1))
      const sessionId = brandString<SessionId>(randomUUID())
      const configOptions = await activate(sessionId, async () => {
        try {
          return await AcpSession.fork(ctx, {
            sessionId,
            seed,
            inheritedEventCount: SessionLogOffset(boundary + 1),
            parentSource: { sessionId: sourceId, endSeq },
            cwd: params.cwd,
            mcpServers: params.mcpServers ?? [],
            agentOptions: agentOptions(config),
            signal,
            notify,
          })
        } catch (error: unknown) {
          if (error instanceof AcpMcpConfigError) {
            throw invalidParams(error.message)
          }
          /* v8 ignore next -- composition reports MCP configuration failures as AcpMcpConfigError only. */
          throw error
        }
      }, 'session/fork', signal)
      return { sessionId, configOptions }
    },

    async resumeSession(params: ResumeSessionRequest, signal: AbortSignal): Promise<ResumeSessionResponse> {
      assertOpen()
      validateWorkspaceParams(params)
      const sessionId = brandString<SessionId>(params.sessionId)
      if (sessions.has(sessionId) || activating.has(sessionId) || ctx.sessions.get(sessionId) !== undefined) {
        throw invalidParams(`session is already active: ${sessionId}`)
      }
      activating.add(sessionId)
      return (async (): Promise<ResumeSessionResponse> => {
        const persisted = (await persistence.stat(sessionId, { signal }))?.header
        if (persisted === undefined || persisted.origin === 'subagent') {
          throw invalidParams(`session is not resumable: ${sessionId}`)
        }
        if (!await sameDirectory(persisted.cwd, params.cwd)) {
          throw invalidParams(`session cwd does not match: ${params.cwd}`)
        }
        let record: AcpSession
        try {
          record = await AcpSession.resume(ctx, {
            sessionId,
            cwd: params.cwd,
            mcpServers: params.mcpServers ?? [],
            agentOptions: agentOptions(config),
            signal,
            notify,
          })
        } catch (error: unknown) {
          if (error instanceof AcpMcpConfigError) throw invalidParams(error.message)
          throw error
        }
        /* v8 ignore start -- the persisted header was checked before resume; the factory restores that exact header. */
        if (!await sameDirectory(record.agent.session.header.cwd, params.cwd)) {
          await record.close('session/resume cwd mismatch')
          throw invalidParams(`session cwd does not match: ${params.cwd}`)
        }
        /* v8 ignore stop */
        /* v8 ignore next 4 -- a real stdio close can race an in-flight resume. */
        if (closed) {
          await record.close('connection closed during session/resume')
          throw internalError('connection closed during session/resume')
        }
        sessions.set(sessionId, record)
        try {
          const configOptions = await record.configOptions(signal)
          record.commandsChanged()
          return { configOptions }
        } catch (error: unknown) {
          sessions.delete(sessionId)
          await record.close('session/resume option discovery failed')
          throw error
        }
      })().finally(() => { activating.delete(sessionId) })
    },

    async listSessions(params: ListSessionsRequest, signal: AbortSignal): Promise<ListSessionsResponse> {
      assertOpen()
      if (params.cwd !== undefined && params.cwd !== null && !isAbsolute(params.cwd)) {
        throw invalidParams(`cwd must be an absolute path: ${params.cwd}`)
      }
      let cursor: SessionListCursor | undefined
      try {
        cursor = decodeSessionListCursor(params.cursor)
      } catch (error: unknown) {
        throw invalidParams((error as Error).message)
      }
      const listed = await persistence.list({ signal })
      const filtered = await Promise.all(listed.map(async ({ header }) => {
        if (
          sessions.has(header.id)
            || activating.has(header.id)
            || ctx.sessions.get(header.id) !== undefined
            || header.origin === 'subagent'
            || header.cwd === undefined
            || !isAbsolute(header.cwd)
        ) return undefined
        if (params.cwd !== undefined && params.cwd !== null && !await sameDirectory(header.cwd, params.cwd)) {
          return undefined
        }
        const hints = cachedSessionHints(header)
        return {
          sessionId: header.id,
          cwd: header.cwd,
          // A Session's activity is its latest human prompt; an unused Session
          // never advances past its creation.
          updatedAt: Math.max(header.createdAt, hints.lastPromptAt ?? 0),
          title: hints.title,
        }
      }))
      const entries = filtered
        .filter((entry): entry is NonNullable<typeof entry> => entry !== undefined)
        .sort((left, right) => right.updatedAt - left.updatedAt || compareSessionIds(left.sessionId, right.sessionId))
      const remaining = cursor === undefined
        ? entries
        : entries.filter(entry => isAfterSessionListCursor(entry, cursor))
      const page = remaining.slice(0, sessionListPageSize)
      const next = remaining.length > page.length ? page.at(-1) : undefined
      return {
        sessions: page.map(({ sessionId, cwd, updatedAt, title }) => ({
          sessionId,
          cwd,
          // The protocol wants RFC 3339 here, not our epoch millis.
          updatedAt: new Date(updatedAt).toISOString(),
          ...title === undefined ? {} : { title },
        })),
        ...next === undefined ? {} : { nextCursor: encodeSessionListCursor(next) },
      }
    },

    async setSessionConfigOption(
      params: SetSessionConfigOptionRequest,
      signal: AbortSignal,
    ): Promise<SetSessionConfigOptionResponse> {
      assertOpen()
      const record = requireSession(brandString<SessionId>(params.sessionId))
      try {
        return { configOptions: await record.setConfig(params.configId, params.value, signal) }
      } catch (error: unknown) {
        if (error instanceof AcpModelConfigError) throw invalidParams(error.message)
        throw error
      }
    },

    async closeSession(params: CloseSessionRequest): Promise<CloseSessionResponse> {
      assertOpen()
      const sessionId = brandString<SessionId>(params.sessionId)
      const record = requireSession(sessionId)
      try {
        await record.close('ACP session closed')
      } catch (error: unknown) {
        throw internalError(`session close failed: ${errorChain(error)}`)
      } finally {
        if (sessions.get(sessionId) === record) sessions.delete(sessionId)
      }
      return {}
    },

    async prompt(params: PromptRequest, requestSignal: AbortSignal): Promise<PromptResponse> {
      assertOpen()
      const record = requireSession(brandString<SessionId>(params.sessionId))
      return record.prompt(params, imagePromptEnabled, requestSignal)
    },

    /**
     * Steer one prompt into the turn this session is already running.
     *
     * Not part of the ACP spec: `_session/steering` is the extension the
     * Claude, Codex, and pi adapters implement and advertise as
     * `_meta.steering.supported`, so a prompt joins the running turn instead
     * of queueing behind it. The returned `outcome` matches that vocabulary:
     * `injected` when a live turn consumed it, and `promptRequired` when
     * nothing was running — the caller then submits an ordinary
     * `session/prompt` and keeps ownership of that turn's lifecycle.
     */
    async steer(params: SteerRequest, signal: AbortSignal): Promise<SteerResponse> {
      assertOpen()
      const record = requireSession(brandString<SessionId>(params.sessionId))
      return record.steer(params, imagePromptEnabled, signal)
    },

    cancel(params: CancelNotification): Promise<void> {
      sessions.get(brandString<SessionId>(params.sessionId))?.cancel()
      return Promise.resolve()
    },
  }

  /* v8 ignore next 4 -- production stdio wiring; tests inject config.stream. */
  const stream: Stream = config.stream ?? ndJsonStream(
    Writable.toWeb(process.stdout) as WritableStream<Uint8Array>,
    Readable.toWeb(process.stdin) as ReadableStream<Uint8Array>,
  )
  const app = createAcpAgentApp({ name: 'deepseek-harness-acp' })
    .onRequest(methods.agent.initialize, ({ params }) => implementation.initialize(params))
    .onRequest(methods.agent.authenticate, async ({ params }) => {
      await implementation.authenticate(params)
      return {}
    })
    .onRequest(methods.agent.session.new, ({ params, signal }) => implementation.newSession(params, signal))
    .onRequest(methods.agent.session.list, ({ params, signal }) => implementation.listSessions(params, signal))
    .onRequest(methods.agent.session.resume, ({ params, signal }) => implementation.resumeSession(params, signal))
    .onRequest(methods.agent.session.fork, ({ params, signal }) => implementation.forkSession(params, signal))
    .onRequest(methods.agent.session.close, ({ params }) => implementation.closeSession(params))
    .onRequest(methods.agent.session.setConfigOption, ({ params, signal }) => implementation.setSessionConfigOption(params, signal))
    .onRequest(methods.agent.session.prompt, ({ params, signal }) => implementation.prompt(params, signal))
    .onRequest(
      STEERING_METHOD,
      // Identity parser: custom methods require one, but the SDK parses below
      // its own error mapping, so validation stays in the handler.
      (params: unknown) => params,
      ({ params, signal }) => implementation.steer(requireSteerRequest(params), signal),
    )
    .onNotification(methods.agent.session.cancel, ({ params }) => implementation.cancel(params))
  const connection = app.connect(stream)
  const conn: AgentContext = connection.client

  let quiescing: Promise<void> | undefined
  const quiesce = (): Promise<void> => {
    if (quiescing !== undefined) return quiescing
    closed = true
    const records = [...sessions.values()]
    // AcpSession.close cancels synchronously before its first await, so every owned
    // prompt stops before any descendant or persistence drain can block.
    quiescing = (async () => {
      const disposals = await Promise.allSettled(records.map(record => record.close('ACP bridge disposed')))
      for (const record of records) {
        /* v8 ignore next -- closed blocks concurrent handlers; each captured record remains mapped until this loop. */
        if (sessions.get(record.agent.session.id) === record) sessions.delete(record.agent.session.id)
      }
      const failures: unknown[] = []
      for (const result of disposals) {
        if (result.status === 'rejected') failures.push(result.reason as unknown)
      }
      if (failures.length > 0) {
        // The production consumer logs this AggregateError through `String`,
        // which renders only its message. Embed every per-session diagnostic,
        // including nested causes and aggregate members, in that message.
        const detail = failures.map(failure => errorChain(failure)).join('; ')
        throw new AggregateError(
          failures,
          `ACP agent teardown failed for ${failures.length} session(s): ${detail}`,
        )
      }
    })()
    return quiescing
  }

  /* v8 ignore start -- production transport rejection and teardown failure. */
  void connection.closed
    .catch((error: unknown) => {
      logger.warn(`acp: connection closed with an error: ${String(error)}`)
    })
    .then(quiesce)
    .catch((error: unknown) => {
      logger.warn(`acp: connection-close teardown failed: ${String(error)}`)
    })
  /* v8 ignore stop */

  ctx.effect(() => quiesce, 'acp.connection')
}

/**
 * Build per-agent options from plugin config without assigning absent optional fields.
 * @param config - ACP provider/model configuration.
 * @returns the configured fields only.
 */
function agentOptions(config: AcpConfig): { provider?: string; model?: string } {
  return {
    ...config.provider !== undefined ? { provider: config.provider } : {},
    ...config.model !== undefined ? { model: config.model } : {},
  }
}

interface SessionListCursor {
  /** The same activity time the listing reports; not the header's creation time. */
  updatedAt: number
  sessionId: string
}

/** Resolve and validate the deployment-owned session page limit. */
function resolveSessionListPageSize(value: number | undefined): number {
  const resolved = value ?? DEFAULT_SESSION_LIST_PAGE_SIZE
  /* v8 ignore start -- Cordis applies the positive-integer Config schema; this protects direct apply callers. */
  if (!Number.isSafeInteger(resolved) || resolved < 1) {
    throw new Error('acp: sessionListPageSize must be a positive safe integer')
  }
  /* v8 ignore stop */
  return resolved
}

/** Decode an opaque keyset cursor without assigning meaning to client metadata. */
function decodeSessionListCursor(value: string | null | undefined): SessionListCursor | undefined {
  if (value === undefined || value === null) return undefined
  if (!/^[A-Za-z0-9_-]+$/.test(value)) throw new Error('session/list cursor is invalid')
  try {
    const decoded: unknown = JSON.parse(Buffer.from(value, 'base64url').toString('utf8'))
    const updatedAt: unknown = Array.isArray(decoded) ? decoded[0] : undefined
    const sessionId: unknown = Array.isArray(decoded) ? decoded[1] : undefined
    if (
      !Array.isArray(decoded)
      || decoded.length !== 2
      || typeof updatedAt !== 'number'
      || !Number.isSafeInteger(updatedAt)
      || updatedAt < 0
      || typeof sessionId !== 'string'
      || sessionId.length === 0
    ) throw new Error('invalid cursor fields')
    const canonical = Buffer.from(JSON.stringify(decoded), 'utf8').toString('base64url')
    if (canonical !== value) throw new Error('non-canonical cursor')
    return { updatedAt, sessionId }
  } catch (_invalidCursor) {
    throw new Error('session/list cursor is invalid')
  }
}

/** Encode the last returned ordering key as an opaque continuation token. */
function encodeSessionListCursor(entry: SessionListCursor): string {
  return Buffer.from(JSON.stringify([entry.updatedAt, entry.sessionId]), 'utf8').toString('base64url')
}

/** Test whether an entry follows the cursor in newest-first list order. */
function isAfterSessionListCursor(entry: SessionListCursor, cursor: SessionListCursor): boolean {
  return entry.updatedAt < cursor.updatedAt
    || (entry.updatedAt === cursor.updatedAt && compareSessionIds(entry.sessionId, cursor.sessionId) > 0)
}

/** Compare opaque session ids by stable UTF-8 bytes, independent of process locale. */
function compareSessionIds(left: string, right: string): number {
  return Buffer.compare(Buffer.from(left), Buffer.from(right))
}

/** Reject workspace features outside the automation contract. */
function validateWorkspaceParams(params: { cwd: string; additionalDirectories?: string[] | null }): void {
  if (!isAbsolute(params.cwd)) throw invalidParams(`cwd must be an absolute path: ${params.cwd}`)
  if (
    params.additionalDirectories !== undefined
    && params.additionalDirectories !== null
    && params.additionalDirectories.length > 0
  ) {
    throw invalidParams('additionalDirectories is not supported')
  }
}

/** Compare existing directories by physical identity and missing paths lexically. */
async function sameDirectory(left: string | undefined, right: string): Promise<boolean> {
  if (left === undefined) return false
  try {
    const [realLeft, realRight] = await Promise.all([realpath(left), realpath(right)])
    return realLeft === realRight
  } catch (_unresolvablePath) {
    return resolve(left) === resolve(right)
  }
}
