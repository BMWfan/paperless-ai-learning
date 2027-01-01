# Isolated upstream4 development and integration tests

SPEC #41 migrates the fork to upstream v4.2.0. See
[the migration ledger](upstream-v4-migration.md) for current verification,
remaining gates and rollback. No production installation or document belongs in
this environment. Do not supply real model credentials to the stack.

## Local application checks

Use Node 22 and the locked dependencies:

```sh
npm ci
npm run typecheck
npm run lint
npm test -- --maxWorkers=1
node --test tests/v4/*.test.mjs
node scripts/audit-historical-evidence.mjs
npm run build
npm run test:e2e
```

Vitest and Playwright use simulated providers. They establish application/API/UI
behavior, not native Paperless compatibility or real-model accuracy. The real
PaddleOCR test remains optional and requires its separate model files.

## Disposable native counterpart

`docker-compose.test.yml` uses its own project **paperless-ai-v4-e2e**,
PostgreSQL 16.16, Redis 8.12.2, the unchanged official Paperless-ngx **3.5.1** image,
and the fork's current Dockerfile. The network is internal; no external LLM is
configured. Runtime limits keep the services within a compact 8-GB memory
budget; this does not establish an 8-GB disk requirement. Docker must have space
for image layers and builds. The managed cloud executor had only 715 MB free,
so the native stack is being qualified on fresh CI runners instead.

```sh
docker compose -p paperless-ai-v4-e2e -f docker-compose.test.yml up -d --build --wait --wait-timeout 600 ai
docker compose -p paperless-ai-v4-e2e -f docker-compose.test.yml run --rm --no-deps runner
```

The AI UI is bound only to `127.0.0.1:3300` (`TEST_AI_PORT` may select another
local port). Its synthetic account is `fixture-user` / `isolated-v4-password`.
These are disposable fixture credentials, never production credentials.
Runtime API tokens are generated inside named fixture volumes and never printed.
Do not upload `/fixtures/runtime.json` or the `ai-data` volume as CI artifacts.

The initializer configures only fixed internal service names. The runner rejects
substituted URLs, unmarked state, unexpected model/instance variables and
unqualified version names before making requests. It also refuses existing
non-fixture documents. The standalone safety tests include negative controls
for accidental production-URL or provider-secret injection.

Fresh fixtures also seed the actual old user/feedback/archive schemas and a
legacy .env for one synthetic native document. The built app performs the
import; source hashes, imported login, retained archives and legacy protection
are checked. An old 3.x application is not executed. Do not retrofit this seed
into an existing fixture; use fresh disposable volumes for qualification.

The native runner exercises real text ingestion, app classification through a
deterministic local protocol fixture, typed-field preview/save, preservation of
unselected values, all eight writable field types (including zero/false,
select, long text and leap-day dates), invalid integer/date rejection, explicit
selected-value clearing, stale-snapshot rejection,
unverified API edits, explicit session review, protected correction replay,
external metadata detection and current-document extraction from learned label
patterns. The native runner also creates a deterministic updated-document assignment
workflow restricted to its fresh synthetic tag. An authenticated app save
triggers the actual native title action. The runner waits for execution, asserts
unknown/pending provenance and no active learned workflow value, retains a
foreign custom field, verifies no model call and disables only that workflow in
finally. Both synchronous and asynchronous native responses are accepted;
workflow-written metadata must never become human-confirmed feedback.
This does not qualify native AI provider integration, scheduled/date triggers
or custom-field title templates.

### Restart without reinitializing data

```sh
docker compose -p paperless-ai-v4-e2e -f docker-compose.test.yml restart ai
docker compose -p paperless-ai-v4-e2e -f docker-compose.test.yml up -d --wait --wait-timeout 120 --no-deps ai
docker compose -p paperless-ai-v4-e2e -f docker-compose.test.yml run --rm --no-deps runner node /fixture/native.mjs restart
```

Stop while preserving synthetic data:

```sh
docker compose -p paperless-ai-v4-e2e -f docker-compose.test.yml stop
```

Reset **only this disposable project** when explicitly wanted:

```sh
docker compose -p paperless-ai-v4-e2e -f docker-compose.test.yml down -v --remove-orphans
```

Never prune Docker globally, change the managed storage driver, or reset the
older `paperless-ai-e2e` stack using this branch.

### PostgreSQL 18 qualification (#114)

The official [ngx 3.4.2](https://github.com/paperless-ngx/paperless-ngx/blob/v3.4.2/docker/compose/docker-compose.postgres.yml)
and [3.5.1](https://github.com/paperless-ngx/paperless-ngx/blob/v3.5.1/docker/compose/docker-compose.postgres.yml)
Compose examples both bundle PostgreSQL 18 (Compose blob SHAs
`705432b67cd20409f19c79b6b27ceaa347ced438` and `705432b67cd20409f19c79b6b27ceaa347ced438`, respectively). The optional overlay
`docker-compose.test.pg18.yml` selects `postgres:18.6-alpine` and the
PostgreSQL 18 parent-directory mount. It uses a distinct database volume and
a distinct project name for **all** media, ngx and Learning volumes. Its three
app services also use a PG18 project-specific image tag to avoid retagging the
PG16 application image. This
is a fresh counterpart, not an in-place major database migration; the PG16 default major, mount and retained project are unchanged by this overlay. The separately qualified 16.16 patch does not change the major or mount. PostgreSQL 19 is not qualified.

Use a new empty PG18 project (never reuse the PG16 name). For a local
disposable run, first verify that the resolved configuration belongs to this
project and that no containers, networks or volumes for this project exist.
Do not start a fresh test on partial retained state:

```bash
set -euo pipefail
export COMPOSE_PROJECT_NAME=paperless-ai-v4-pg18-e2e
export COMPOSE_FILE=docker-compose.test.yml:docker-compose.test.pg18.yml
export EXPECTED_POSTGRES_MAJOR=18
export TEST_AI_PORT=0
docker compose config --format json | python3 tests/v4/verify_postgres_fixture.py
containers="$(docker ps -aq --filter label=com.docker.compose.project="$COMPOSE_PROJECT_NAME")" || exit 1
volumes="$(docker volume ls -q --filter name="$COMPOSE_PROJECT_NAME")" || exit 1
networks="$(docker network ls -q --filter name="$COMPOSE_PROJECT_NAME")" || exit 1
test -z "$containers$volumes$networks" || exit 1
docker compose up -d --build --wait --wait-timeout 600 ai
python3 tests/v4/verify_postgres_fixture.py --live
docker compose run --rm --no-deps runner
```

CI exercises the PG18 and PG16 variants with independent names and fresh
matching volume sets, including native ingestion, typed custom fields,
workflow provenance, Learning, app restart and the official ngx 3.4.2→3.5.1
upgrade using each database major. The guard compares PostgreSQL's actual
version through the ngx Django connection and the DB container. A rollback
of this **fresh-fixture qualification** simply stops the PG18 project and
uses the unchanged PG16 project; never attach PG18 volumes to PG16. A
retained-volume major migration and rollback (logical dump/restore, paired
media/Learning snapshots and restore verification) are **not** authorized by
this overlay and would require separate evidence before changing the pinned
default. No production migration is implied.

## CI qualification and version upgrades

`learning-e2e.yml` checks an unchanged 3.5.1 image and a separate 3.4.2 fixture for each PostgreSQL major
upgraded to 3.5.1 with its own database/media volumes retained. It restarts the
real app to check persisted pending/confirmed learning. The workflow uses no
external model secrets and cannot publish images. The baseline passed at `baa6628` in [run 44465414428](https://github.com/BMWfan/paperless-ai/actions/runs/44465414428);
subsequent runtime changes require fresh qualification. This does not establish
real-model accuracy or configured native workflow execution.

The ordinary `ci.yml` checks TypeScript, lint, application tests, historical
hashes, build and simulated browser flows. Release-policy tests still enforce
manual-only GHCR publishing and no Discord notification. Main merge, release,
publication and deployment need their existing separate owner approvals.

## Dependency maintenance

Retain Node 22 across build, CPU/CUDA runtime, mocks and CI until a deliberate
major migration qualifies every target. Historical Node/Ollama Dockerfiles
retain their recorded versions; reproduce at the original commit. Dependabot
filters only version-update types for these exact image names; this is not
a waiver of security review. Docker security alert availability is not assumed.
Patch/minor updates to current images remain eligible for qualification. PG16 patch maintenance keeps the existing major/mount; the live guard verifies the exact server version from both ngx and PostgreSQL. PDFium remains optional; the real WASM renderer is tested with a small synthetic two-page PDF without model weights.

The current official ngx fixtures bundle a newer PostgreSQL/Valkey combination
than this counterpart. PostgreSQL 19 is beyond that bundled baseline and a
major data-format change: use a wholly fresh synthetic project with matching
database/media/Learning volumes and qualify a separate migration before changing
the pin. Never pair a newly empty database with old media and learned state.
Redis 8 is a fixture-only Redis-compatible broker upgrade, not a production
recommendation. The native CI must exercise real ingestion, workflow, restart
and official ngx upgrade using the actual Redis version before acceptance.

## Historical 3.x tools

The old `tests/e2e/cloud-test.py`, old browser/model Dockerfiles and archived
quality experiments belong to their recorded 3.x commits. They are not valid
4.x startup/reset/quality commands. Reproduce a historical result using its
recorded source and hashes; never relabel it as a current run. Automatic legacy
model experiments are disabled on 4.x; manual historical workflows check for
the legacy runtime before any model step. Real-model quality is a separate,
explicitly bounded experiment, not part of this native protocol fixture.


## CI action runtime maintenance (SPEC #46)

GitHub Actions execute their own JavaScript runtime independently of the app's
Node version. Validation actions now use Node24-based releases: checkout7,
setup-node7, setup-python7, upload-artifact7, download-artifact8 and Docker
setup/login4/build-push7. The manual policy path uses github-script v9.0.0 pinned to `3a2844b7e9c422d3c10d287c895573f7108da1b3`. App tests
and builds still explicitly use Node22. GitHub-hosted runners support the new
action runtime; self-hosted runners would need compatible runner versions.

Checkout7 blocks unsafe fork checkouts in privileged pull_request_target and
workflow_run contexts; these workflows use neither trigger. setup-node7's ESM
change does not change our selected app runtime or introduce registry auth.
Artifact uploads keep the default archive format/names; download-artifact8
fails on digest mismatch instead of merely warning. This is intentional.
The manual github-script action still loads local CommonJS policy modules. Both exact v9 workflow script blocks were exercised offline against a synthetic loopback GitHub API and mocked registry responses; disabled publication, absent exact CI, existing image tag and registry authentication failure reject. No live dispatch or registry access.
No workflow trigger, permission, publication gate or legacy model guard changes.
The stale-bot action now uses the reviewed v11 commit; its issue-only opt-in schedule and permissions remain unchanged. Qualify against synthetic mocked issues without dispatching the live schedule.
Manual-only legacy experiments and publication are statically checked, never
dispatched to validate this update. Revert the isolated maintenance commit to
roll back action references. Current PR CI provides execution evidence; offline
policy tests alone do not establish hosted-action compatibility.

## Historical Qwen3 readiness evidence (SPEC #20)

The [Qwen3 readiness report](qwen3-extraction-readiness.md) documents the
completed 3.x experiment. Its 20 recorded attempts include one timeout, so the
stop gate prevented phase two. The original inputs, report and compressed
responses are retained under [tests/qwen3-readiness](../tests/qwen3-readiness).

Run the archived contract tests in a separate checkout of
`2b899a2e8147c1a42107c877d12971c04c09e5db`, with LF line endings and the
locked dependencies for that revision. The harness verifies hashes of that
revision's files, including its workflow. Under Node 22 and Python:

```sh
node --test tests/qwen3-readiness.test.js
python -m unittest discover -s tests/qwen3-readiness -p 'test_*.py'
```

These commands use fixtures and archived responses. The 4.x workflow remains
unchanged. Do not dispatch the historical model profiles or rerun inference.
