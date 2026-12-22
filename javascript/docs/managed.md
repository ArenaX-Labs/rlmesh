# The managed platform's API

`rlmesh/managed` is the managed platform's public HTTP API as an SDK, in Node
and in browsers alike: plain `fetch`, no wasm and no native addon, so
importing it loads neither. It has one function
for each operation, which takes `{ client, path, query, body }`:

```js
import {
  createClient,
  createEvaluation,
  getEvaluation,
  getEvaluationScores,
  listEvaluations,
} from "rlmesh/managed";

const client = createClient({ apiKey }); // or { getAccessToken }; in Node, optional
const { data, error, response } = await createEvaluation({ client, body: request });
if (error) throw error; // a ManagedError: status, code, message, requestId
const evaluation = (await getEvaluation({ client, path: { id: data.id } })).data;
const scores = await getEvaluationScores({
  client,
  path: { id: data.id },
  query: { groupBy: "task" },
});
const page = await listEvaluations({ client, query: { tag: ["team:vla"], limit: 50 } });
```

Without `client`, a function uses the package's default client. Each call
resolves to `{ data, error, response }`; pass `throwOnError: true` to have it
throw instead. Either way a non-2xx answer is a `ManagedError` with the HTTP
`status`, the platform's `code` and `message`, `error` (the body's
`{ code, message, details }`) and `requestId`. `streamEvaluationEvents`
returns `{ stream }`, an async iterator of parsed frames
(`EvaluationStreamFrame`, the first an `EvaluationStreamSnapshot`) that
reconnects with backoff. Anything else Hey API's client offers
(interceptors, `client.setConfig`, `client.get` for a raw request) works as
[its docs](https://heyapi.dev/openapi-ts/clients/fetch) describe.

Credentials: `apiKey`, else `getAccessToken` (a browser session). In Node an
unset key falls back to `RLMESH_API_KEY`, then to the signed-in CLI
(`rlmesh token --json`, after `rlmesh login`; `profile` picks a CLI profile),
whose token is refetched once on a 401, and an unset `baseUrl` to
`RLMESH_PLATFORM_URL`, then to that profile's platform. The default client
does the same, so in Node a call with no `client` works once you are signed
in. Browsers get none of these fallbacks: pass a `client`, or set the default
one's token with `client.setConfig({ auth })`.
