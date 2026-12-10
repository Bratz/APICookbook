# Plan: Angular pages in Build & run

Status: plan, written 2026-12-10. Not started. Each phase that changes agent_runtime or the sandbox host
needs the owner's yes before it starts.

## Goal

When a task asks for an Angular front end, the agent builds one, the project's tests pass, and the
preview shows it working. Plain HTML, CSS and JavaScript stay the default: Angular is used only when the
task names it.

## Where things stand

- **Plain JavaScript already works.** Pages are `static/index.html`, `app.js` and `styles.css`, served by
  Flask or FastAPI (`agent_runtime/steering/tech.md`). The preview loads the page's own files inline
  (commit c68a3f8) and saves download links (8dc9f40).
- **Angular cannot work today:**
  - The sandbox has no npm and no internet, so no Angular package can be installed during a run
    (`agent_runtime/steering/product.md:25`).
  - The image's Node.js is Debian bookworm's own (18.x). Current Angular needs Node 20.19 or newer.
  - The preview passes only `fetch` calls; Angular's HTTP client uses `XMLHttpRequest` unless told
    otherwise. Lazy-loaded chunks cannot load in the preview frame.

## The shape

The back end stays Python. Angular is only the page:

```
app.py            Flask or FastAPI: the API, and the built page from web/dist/
bank.py, api/     as today
web/              the Angular source (src/app/..., angular.json, package.json)
web/dist/         ng build output, served by app.py
tests/            pytest, as today: API tests, plus checks on the built page
preview.json      {"kind": "page", "command": "python app.py", "port": 5000}
```

This keeps every rule that holds today: the API tests, the read-only bank, the write approvals, the
preview command. Only the page's build step is new.

## Phases

### 1. The sandbox image (agent_runtime, sandbox host)

Progress 2026-12-10: the Dockerfile and verify-host.sh changes are written, with Node.js 26.15.0 (the current
LTS, arm64 tarball checked by SHA-256) and Angular 22.3.1, which needs Node 22.22.3, 24.15 or 26+.
Deployed 2026-12-10 (commits d7209f7, 73400fa; the official arm64 Node needs libatomic1). Measured by
verify-host.sh in a worker with a run's limits (gVisor, 1 CPU, 1.5 GB, read-only root, linked node_modules):
**`ng build` of the starter page took 10 s.** All host checks passed. Phase 1 is done; the 60 s stop line
was not reached.

- `agent_runtime/sandbox/Dockerfile`:
  - Node.js 22 LTS from the official arm64 tarball (the sandbox host is aarch64), with npm, in place of
    Debian's `nodejs`. Java and Python unchanged.
  - A ready Angular workspace at `/opt/angular` with its `node_modules` installed at image build time,
    one pinned Angular version (decision 1), `NG_CLI_ANALYTICS=false`.
- Image size grows by about 300 to 500 MB. Keep the current image under its own tag so the change can be
  undone by switching the tag back.
- `agent_runtime/sandbox/verify-host.sh`: add checks that run in a hardened worker (read-only root, no
  network): `node --version` is 22, and `ng build` of the template finishes and writes `dist/`.
- Measure `ng build` time inside gVisor. A run has 900 s in total; if one build takes more than about
  60 s, stop and decide before going on.

### 2. The agent's instructions (agent_runtime/steering, the prompt)

Progress 2026-12-10: written and tested, not deployed. tech.md, structure.md and product.md carry the
Angular rules below; check.py judges web/src (.ts included) and skips web/dist and .angular; a run's
commit leaves out the linked web/node_modules and .angular/ (projects.finish_run). The package list lives
in product.md, which bancs.py loads, so bancs.py itself did not change. Decided while writing it: the
built web/dist/ is committed, so the preview and the release serve it with no Node step.

Change these together, as the Dockerfile header says:

- `steering/product.md`: the installed list names Node.js 22 and the Angular workspace at `/opt/angular`;
  "nothing can be installed" stays true.
- `steering/tech.md`: a short Angular section:
  - Only when the task names Angular; otherwise plain JavaScript.
  - Start from `/opt/angular` (copy the source files; link `node_modules`, never copy it).
  - `provideHttpClient(withFetch())`, so API calls go through `fetch`.
  - `withHashLocation()` for routing, and no lazy-loaded routes, so the build is one bundle.
  - `ng build` before finishing; `app.py` serves `web/dist/<name>/browser/`.
- `steering/structure.md`: the `web/` layout above.
- `steering/check.py`: the house-style rule reads `web/src/styles.css` when `web/` exists, and accepts a
  page served from `web/dist/`.
- `src/decode/tools/bancs.py`: the package list in the agent's prompt.

### 3. The preview (frontend/index.html, Cookbook)

Result 2026-12-10: no change needed. The trial project's built page (index.html, a 230 KB
main-*.js module, styles-*.css) loads in the project preview through the inlining from c68a3f8, and
its API calls go through the relay. Known gap: the run page lists files only up to 200 KB each, so it
leaves out main-*.js; the project, its preview and its zip keep it. Not checked: the run page's own
"Open preview" before saving.

- Check an Angular build in the preview: `index.html` with `<script type="module" src="main-*.js">`,
  `polyfills-*.js` and `styles-*.css`. The inlining added in c68a3f8 should cover them; confirm with a
  real build.
- If Angular's `<base href="/">` breaks anything inside the preview frame, the preview drops or rewrites
  it.
- No other preview change is planned: `withFetch()` and hash routing keep Angular inside what the
  preview already relays.

### 4. Tests and evals

Result 2026-12-10: the eval task evals/build/page-angular-ladder (the ladder for 146020, with the route
and bucket rules fixed in its instruction). Its reference is the trial project's files (favicons and
package-lock.json left out). Hidden tests: the page is Angular built the house way (web/dist kept,
node_modules linked, withFetch, no lazy routes or [innerHTML], the served page loads its module), the
ladder matches the bank's own list on two dates, a bad date gets 400. The grader now reads only web/src
of an Angular page for foreign URLs (the starter files and the build carry Angular's own links) and
accepts web/src/index.html as the page. tests/test_build_eval.py: 100 passed. Not yet run: the
operator's `python -m backend.build_eval references` on the VM, which checks the reference against the
live bank, and a paid eval run of the task.

- Angular's own unit tests need a browser, which the sandbox does not have. The project's tests stay
  pytest: API tests as today, plus checks that `web/dist` exists, `index.html` loads its bundle, and the
  page's text follows the page design rules.
- `backend/build_eval.py`: one new eval task, "build a small Angular page for a customer's accounts",
  graded like the others: tests pass, preview starts, the page answers.
- `agent_runtime` unit tests for the `check.py` changes.

### 5. Try it on a real project

Result 2026-12-10: one run, 250 s, $0.86 (limit $3), saved as the project angular-ladder. The agent
followed the new rules (web/ from /opt/angular with a linked node_modules, ng build, web/dist kept, app.py
serving it); 8 of 8 requirements done and tested. The saved project has no node_modules or .angular.
In the live preview, 146020 as of 2030-07-01 shows Expired 3 (USD 3,120), 0 to 6 months 8 (USD 16,000),
6 to 12 months 3 (USD 3,000), as Trade Desk 360 does; moving the date to 2030-08-01 reloads it
(6 expired, USD 9,820; the total stays USD 22,120).

- One paid run, inside a spending limit the owner sets: an Angular version of one Trade Desk 360 panel
  (the expiry ladder), in a new project, so trade-desk-360 is not touched.
- Check in the live preview: the page loads, picks a customer, shows the ladder.

## Order and size

| Phase | Changes | Needs a yes for | Rough size |
|---|---|---|---|
| 1 | Dockerfile, verify-host.sh, image rebuild | agent_runtime, sandbox host | half a day, mostly build and measure |
| 2 | steering, check.py, bancs.py | agent_runtime | half a day |
| 3 | frontend/index.html, only if needed | deploy (push) | an hour or two |
| 4 | tests, one eval task | agent_runtime | a few hours |
| 5 | one paid run | spending | one run |

Phase 1's measurement decides whether the rest goes ahead.

## Decisions for the owner

1. **Angular version.** Pin one, for example the latest long-term-support version at the time of the
   image build. Updating it later means a new image.
2. **Opt-in only, or the default for pages?** This plan says opt-in: plain JavaScript stays the default,
   because it needs no build and keeps runs shorter and cheaper.
3. **Image size.** About 300 to 500 MB more on the sandbox host, for every worker.
4. **Angular tests.** No browser in the sandbox, so no Angular unit tests (decision: accept pytest
   checks on the built page, or add a headless browser to the image, which is much larger).

## Risks

- `ng build` may be slow or run short of memory under gVisor; phase 1 measures this before anything
  else changes.
- Runs get longer and cost more: the agent writes more files and builds before finishing.
- A linked `node_modules` on a read-only path may confuse the Angular builder; phase 1 tests it.
- Nothing here changes the bank rules: still GET-only, writes still wait for the visitor's approval.
