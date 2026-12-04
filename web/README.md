# The management interface

Svelte + Vite, served by the S1 binary as static assets. S2 has no UI.

```sh
npm ci               # the lockfile is committed; see DEPS.md
npm run dev          # proxies every non-Vite path to S1 on 127.0.0.1:8080
npm run build        # emits dist/
```

Then point S1 at the build:

```sh
AGENT_S1_WEB_ROOT=$PWD/dist cargo run -p agent-s1 -- --dev /tmp/s1
```

Until it is built, S1 serves a page saying so rather than a blank 404.

`dist/` is gitignored. A build is produced by whoever is running the thing — there
is no committed build, so a stale one cannot be what you are looking at.

## Tests

Three tiers, cheapest first.

```sh
cargo test -p agent-s1 --test web_fixtures   # the mocks still match the service
npm run test:e2e                             # browser, mocked responses
npm run test:e2e:live                        # browser, real binary
```

The fixture test is the one that makes the mocked tier worth running: a browser
test against fixtures only proves what the interface does with *those* answers, so
the fixtures are checked against S1's own schemas in Rust. The mocked tier then
asserts the rules in `SPEC.md` — absent is not zero, no figure without `n`, a
refusal is rendered rather than guessed at — because a mock can produce the refusal
and the thin sample on demand, which a live service will not do to order.

The live tier is a smoke test, not a second suite: it serves `dist/` from the real
binary and walks the views, which is what catches an asset path or an auth header
that only the dev proxy was making work. It needs a built `dist/` and a running
`agent-s1`; CI runs it on master and on changes under `web/` or `crates/s1/`.

## What the views are for

| View | What it answers |
|---|---|
| Served surface | What can the outside world actually call, per protocol, against which schemas? |
| Swarms | Which members are serving, which candidates are being measured on the live system, and what is each one's fitness **with `n`**? |
| Promotions | What is waiting to be incorporated, on what evidence (live versus inbound), and what is still blocking it? |
| Allocation | What shares and bounds are in force, what would change, who signed it, and which instances have picked it up? |
| Capacity | Is front-facing p99 under the target, how much capacity is internal work getting, and **why** did the controller settle there? |
| Operations | Experiments, queue depth with reserved cost, budget spend, and the kill switch. |

`SPEC.md` is what this interface is *for*: the four acts it exists to make safe, the
seven rules it holds to as acceptance criteria, and the full view inventory. The
table above is the subset that is built today.

## Rules this UI follows

- **No permission is guessed.** Controls are not hidden by role; the request is
  sent and the service's refusal is shown, because the refusal names the role it
  would need.
- **No bare numbers.** `Distribution.svelte` refuses to render a figure without
  `n`, and marks a thin one.
- **No payload view.** The event surfaces show kinds and sequences. A `no_sample`
  run has no payload to show — for any role, including admin.
- **The feed is a read like any other.** It carries a bearer token, which is why it
  is read with `fetch` rather than `EventSource`, and it says whether it is connected
  and when it has fallen behind the window — an empty list must not be able to mean
  two different things.
- **Nothing calls S2.** Every action here changes S1 state or produces a signed
  artifact a deployment pulls.
