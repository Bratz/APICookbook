#!/usr/bin/env bash
# ============================================================================
# Switch the SQL agent between the made-up sample schema and the EDL model (stage B of E4 in
# docs/edl-sandbox-plan.md). Run it from the repo root, on the VM or on a CI runner:
#
#   bash deploy/oci/sql/load_edl.sh edl    load the EDL rows and use the EDL semantic store
#   bash deploy/oci/sql/load_edl.sh demo   go back to the sample schema's semantic store
#   bash deploy/oci/sql/load_edl.sh drafts bring the EDL store's draft files up to the repository's
#   bash deploy/oci/sql/load_edl.sh metrics add the confirmed metrics to the EDL store and publish them
#   bash deploy/oci/sql/load_edl.sh publish publish every draft view with no rule error, with its joins
#   bash deploy/oci/sql/load_edl.sh texts   write the model's drafted texts of sql_data/edl/analyst_94 into the drafts
#
# "publish" is the owner's decision of 2026-12-01 (deploy/oci/sql/publish_drafts.py): the draft views
# that pass the rules go live, and the joins between live views are confirmed when they pass the
# rules. It works on a copy first and stops when an analyst holds a lock.
#
# "metrics" adds the metrics of sql_data/edl/add_metrics.py to this machine's drafts and publishes a
# new version with the views that are published now. It stops and changes nothing when the publish
# would also change something else (see deploy/oci/sql/publish_metrics.py).
#
# "drafts" adds a draft file that this machine does not have, and replaces one that is an older
# version from the repository. A draft file that was edited on this machine (it matches no version
# in the repository's history) is kept, unless FORCE=1. It publishes nothing.
#
# "edl" restores sql_data/edl/edl_api_dump.sql into the schema "edl" of the SQL agent's database,
# beside the sample schema, in one transaction. The read-only user gets SELECT on it and nothing
# more. Then the semantic store in the app's data volume is swapped; the other store is kept beside
# it, so going back loses nothing. Users, the spend ledger and the logs are not touched.
# The app reads the store at each question, so no restart is needed.
# Safe to run again: "edl" loads the rows again and leaves an EDL store that is in use as it is.
# It prints counts only.  DOCKER="docker" on a machine where docker needs no sudo.
# ============================================================================
set -euo pipefail
MODE=${1:?say edl, demo, drafts, metrics, publish, texts, edits or coverage}
DOCKER=${DOCKER:-sudo docker}
DUMP=sql_data/edl/edl_api_dump.sql
STORE=sql_data/edl/test_store/semantics

app() { $DOCKER exec -u 0 cookbook-sql-app "$@"; }
db() { $DOCKER exec -i cookbook-sql-db psql -U "${2:-postgres}" -d postgres -v ON_ERROR_STOP=1 -qAt -c "$1"; }
in_use() { app sh -c 'cat /data/semantics/STORE_NAME 2>/dev/null || echo demo'; }
swap() {  # swap <name in use> <name wanted>
  app sh -c "mv /data/semantics /data/semantics.$1 && mv /data/semantics.$2 /data/semantics"
}

case "$MODE" in
edl)
  [ -f "$DUMP" ] && [ -f "$STORE/published/current" ] || { echo "run this from the repo root: $DUMP or $STORE is missing"; exit 1; }
  # 1. The rows. One transaction: a failed load leaves the old rows in place.
  { echo "SET client_min_messages = warning; BEGIN; DROP SCHEMA IF EXISTS edl CASCADE;"
    cat "$DUMP"
    echo "GRANT USAGE ON SCHEMA edl TO edl_reader; GRANT SELECT ON ALL TABLES IN SCHEMA edl TO edl_reader; COMMIT;"
  } | $DOCKER exec -i cookbook-sql-db psql -U postgres -d postgres -v ON_ERROR_STOP=1 -q >/dev/null
  # 2. The database must hold exactly the rows of the dump.
  in_dump=$(awk '/^COPY /{c=1;next} /^\\\.$/{c=0} c{n++} END{print n+0}' "$DUMP")
  tables=$(db "SELECT count(*) FROM pg_tables WHERE schemaname = 'edl'")
  in_db=$(db "SELECT coalesce(sum((xpath('/row/c/text()', query_to_xml(format('SELECT count(*) AS c FROM edl.%I', tablename), false, true, '')))[1]::text::bigint), 0) FROM pg_tables WHERE schemaname = 'edl'")
  echo "rows: $in_db in $tables tables (the dump holds $in_dump)"
  [ "$in_db" = "$in_dump" ] && [ "$in_db" -gt 0 ] || { echo "the database does not hold the rows of the dump"; exit 1; }
  # 3. The read-only user can read the schema and cannot write to it.
  db "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'edl'" edl_reader >/dev/null
  if db "CREATE TABLE edl.load_check ()" edl_reader >/dev/null 2>&1; then echo "the read-only user can write"; exit 1; fi
  echo "the read-only user can read the schema and cannot write"
  # 4. The semantic store.
  if [ "$(in_use)" = edl ]; then
    echo "semantic store: the EDL store is already in use, left as it is"
  else
    if app test -d /data/semantics.edl; then
      echo "semantic store: using the EDL store that was kept on this machine"
    else
      $DOCKER cp "$STORE" cookbook-sql-app:/data/semantics.edl
      app sh -c 'rm -f /data/semantics.edl/locks.json && echo edl > /data/semantics.edl/STORE_NAME && chown -R app /data/semantics.edl'
    fi
    swap demo edl
  fi
  ;;
demo)
  if [ "$(in_use)" = edl ]; then swap edl demo; else echo "semantic store: the sample store is already in use"; fi
  ;;
drafts)
  [ "$(in_use)" = edl ] || { echo "the EDL store is not in use: run this with edl first"; exit 1; }
  added=0; same=0; replaced=0; kept=0
  for file in "$STORE"/draft/*.yaml; do
    name=$(basename "$file")
    there="/data/semantics/draft/$name"
    if ! app test -f "$there"; then
      action=add
    else
      on_machine=$(app sha256sum "$there" | cut -d' ' -f1)
      if [ "$on_machine" = "$(sha256sum < "$file" | cut -d' ' -f1)" ]; then
        same=$((same + 1)); continue
      fi
      # Is the file on this machine an older version from the repository? Then no edit is lost.
      action=keep
      for commit in $(git log --format=%H -- "$file"); do
        if [ "$on_machine" = "$(git show "$commit:$file" | sha256sum | cut -d' ' -f1)" ]; then action=replace; break; fi
      done
      [ "${FORCE:-0}" = 1 ] && action=replace
    fi
    if [ "$action" = keep ]; then
      echo "kept, it was edited on this machine: $name"; kept=$((kept + 1)); continue
    fi
    $DOCKER cp "$file" "cookbook-sql-app:$there"
    app chown app "$there"
    if [ "$action" = add ]; then added=$((added + 1)); else replaced=$((replaced + 1)); fi
  done
  echo "draft files: $added added, $replaced replaced by a newer version, $same the same, $kept kept"
  $DOCKER exec cookbook-sql-app python -c "
from backend import sql_routes
store = sql_routes.store()
views = [d['name'] for m in store.models().values() for d in m['datasets']]
held = store.held_back()
published = set(store.index().views)
print('drafts:', len(views), 'views in', len(store.models()), 'families | held back at a publish:', len(held), '| published views with a rule error:', len(held & published))"
  ;;
metrics)
  [ "$(in_use)" = edl ] || { echo "the EDL store is not in use: run this with edl first"; exit 1; }
  $DOCKER cp sql_data/edl/add_metrics.py cookbook-sql-app:/tmp/add_metrics.py
  $DOCKER cp deploy/oci/sql/publish_metrics.py cookbook-sql-app:/tmp/publish_metrics.py
  $DOCKER exec cookbook-sql-app python /tmp/publish_metrics.py /data /tmp/add_metrics.py
  ;;
publish)
  [ "$(in_use)" = edl ] || { echo "the EDL store is not in use: run this with edl first"; exit 1; }
  $DOCKER cp deploy/oci/sql/publish_drafts.py cookbook-sql-app:/tmp/publish_drafts.py
  $DOCKER exec cookbook-sql-app python /tmp/publish_drafts.py /data
  ;;
texts)
  # View by view, and only where a view has no note and a column no meaning: "drafts" replaces whole
  # files, and the files on this machine hold the joins that a publish confirmed. It publishes nothing.
  [ "$(in_use)" = edl ] || { echo "the EDL store is not in use: run this with edl first"; exit 1; }
  $DOCKER exec cookbook-sql-app rm -rf /tmp/texts
  $DOCKER exec cookbook-sql-app mkdir /tmp/texts
  $DOCKER cp sql_data/edl/apply_more.py cookbook-sql-app:/tmp/texts/apply_more.py
  $DOCKER cp sql_data/edl/analyst_94 cookbook-sql-app:/tmp/texts/analyst_94
  $DOCKER exec cookbook-sql-app python /tmp/texts/apply_more.py analyst_94 /data
  ;;
edits)
  # The analyst's edits of sql_data/edl/ba_edits.py, published alone; it stops when anything else would change.
  [ "$(in_use)" = edl ] || { echo "the EDL store is not in use: run this with edl first"; exit 1; }
  $DOCKER cp sql_data/edl/ba_edits.py cookbook-sql-app:/tmp/ba_edits.py
  $DOCKER cp deploy/oci/sql/publish_edits.py cookbook-sql-app:/tmp/publish_edits.py
  $DOCKER exec cookbook-sql-app python /tmp/publish_edits.py /data /tmp/ba_edits.py
  ;;
coverage)
  # Read-only: how much of the published store the EDL test sets cover (deploy/oci/sql/coverage.py).
  [ "$(in_use)" = edl ] || { echo "the EDL store is not in use: run this with edl first"; exit 1; }
  $DOCKER exec cookbook-sql-app rm -rf /tmp/coverage
  $DOCKER exec cookbook-sql-app mkdir /tmp/coverage
  # exact counts: the table statistics can be stale after a load
  db "SELECT table_name || '|' || (xpath('/row/c/text()', query_to_xml(format('SELECT count(*) AS c FROM edl.%I', table_name), false, true, '')))[1]::text FROM information_schema.tables WHERE table_schema = 'edl'" > /tmp/coverage_rows.txt
  $DOCKER cp /tmp/coverage_rows.txt cookbook-sql-app:/tmp/coverage/rows.txt
  rm -f /tmp/coverage_rows.txt
  for f in sql_data/edl/testset*.py; do $DOCKER cp "$f" cookbook-sql-app:/tmp/coverage/; done
  $DOCKER cp deploy/oci/sql/coverage.py cookbook-sql-app:/tmp/coverage_main.py
  $DOCKER exec cookbook-sql-app sh -c 'python /tmp/coverage_main.py /data /tmp/coverage/rows.txt /tmp/coverage/testset*.py'
  ;;
*) echo "say edl, demo, drafts, metrics, publish, texts, edits or coverage"; exit 1 ;;
esac

$DOCKER exec cookbook-sql-app python -c "
from backend import sql_routes
index = sql_routes.store().index()
print('in use: the $(in_use) store, version', index.version, 'with', len(index.views), 'views')"
