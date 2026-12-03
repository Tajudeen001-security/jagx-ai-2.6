# JagX Intelligence API

The original local-model routes remain unchanged:

- `GET /health`
- `GET /v1/models`
- `POST /v1/completions`
- `POST /v1/chat`

## Hosted intelligence endpoint

`POST /v1/intelligence/chat` exposes the provider gateway and registered research, coding, and education specialists. It is deliberately disabled unless a server-side access key and a hosted model provider are configured.

Required server environment:

- `JAGX_API_ACCESS_KEY`: private client access secret. Send it as `X-JagX-API-Key`.
- `JAGX_PROVIDER_BASE_URL`: administrator-configured OpenAI-compatible API base URL.
- `JAGX_PROVIDER_API_KEY`: provider credential; never send this to clients.
- `JAGX_PROVIDER_MODEL`: configured model identifier.

Optional web research:

- `SERPER_API_KEY`: enables explicitly requested web research. Without it, `use_web: true` returns HTTP 503; no silent fallback occurs.

Example request:

```http
POST /v1/intelligence/chat
Content-Type: application/json
X-JagX-API-Key: <your-server-issued-client-key>

{
  "prompt": "Research current renewable energy policy in Nigeria",
  "max_tokens": 512,
  "temperature": 0.2,
  "use_web": true,
  "web_limit": 5
}
```

The response includes the assistant message, provider/model identifiers, selected specialist, and source records (when web search is enabled). Search snippets are evidence, not full articles; users should open and verify primary sources.

## Security and deployment notes

- Never commit provider keys or client access keys to Git.
- Use HTTPS in production and store secrets in the deployment platform's secret manager.
- The shared access-key check is a minimal gate, not a complete identity system. Before public launch, add per-user authentication, key rotation/revocation, rate limiting, quotas, abuse monitoring, and request audit logs at the API gateway.
- The endpoint does not expose arbitrary provider URLs or credentials to callers.
- The existing local nano model remains experimental and is not silently substituted for a missing hosted provider.
- Camera capture/upload is not exposed by this endpoint yet; browser/mobile permission and authenticated upload design remain a separate task.
