#!/usr/bin/env bash
# The CRAF'd delivery launcher.
#
# The delivery protocol lives in tools/launcher/postprocessor.sh (ADR-022) — registry
# first, then conda, then the #294 capability assertion, then the environment. This file
# carries only what is genuinely CRAF'd's: which conda environment, and which
# views-postprocessing build.

# Shared with un_fao: both install the same package into the same prefix.
POSTPROCESSOR_ENV_NAME="views-postprocessing"

# An IMMUTABLE tag. views-models#294 is the scar: `@main` was once 208 commits behind,
# carried no wire modules, and would have run green while delivering the legacy artifact.
#
# Was `3286eabe...` (views-postprocessing origin/main as of 2026-08-11, the first state
# containing views_postprocessing/crafd/) with the note "move it to a tag the day
# views-postprocessing cuts one that contains crafd". **That day was 2026-08-13**: tag
# `1.1.0` (`1e21d723`) carries crafd AND views-postprocessing#222 — the C-79 fix,
# `if success is not True:` replacing the fail-open `if success is False:`.
#
# Moving it is not optional housekeeping. Both launchers install into the SAME prefix
# (POSTPROCESSOR_ENV_NAME above, shared with un_fao). Leaving this on 3286eab means any
# un_crafd run — the views-crafdapi D4 dry run, for instance — DOWNGRADES the shared
# environment to the fail-open build, and `tools/launcher/postprocessor.sh` does not check
# that a later reinstall succeeded (no set -e, no `|| return 1`), while the #294 capability
# assertion passes on the stale build anyway. That is a live path back to C-135 on the
# armed FAO delivery. Same shared-prefix argument as the numpy pin in requirements.txt.
#
# Moved again to `1.1.1` on 2026-08-24 (#403), for the same shared-prefix reason one step
# on: 1.1.0 fixed the UPLOAD gap and still carried a DOWNLOAD one (views-postprocessing
# #268) — the defect that killed this launcher's first delivery attempt on 2026-08-13.
# Both launchers moved together; leaving either on 1.1.0 re-creates the downgrade path
# described above, now with un_crafd armed as well.
#
# Moved to `1.4.0` on 2026-09-29 (#439), and the shared-prefix argument above is again the
# reason BOTH moved rather than only the leg that failed. 1.1.1's findability guard checked
# two artefacts out of the 110 a run uploads, by returned file id rather than by name — so
# the first-ever FAO delivery reported "Postprocessor Run Completed" while being unservable
# (views-postprocessing#314, and views-pipeline-core#551 for the producer half). CRAF'd runs
# the identical code down to the shared `_assert_delivery_is_findable`, so the defect is
# byte-identical on this leg and has simply not fired here yet — the same sentence the 1.1.1
# note above had to write about #268. Leaving un_crafd on 1.1.1 would also downgrade the
# shared prefix out from under an armed FAO delivery, which is the C-139 path.
#
# Moved to `1.5.0` on 2026-12-01 (#757), and here the shared-prefix argument is the lesser
# half. 1.5.0 is the FIRST build that can write into a second Appwrite project:
# `crafd/managers/crafd.py` calls `assert_audience_is_not_the_shelf` with
# `audience_project_id`, `shelf_project_id` and `audience_credential`, and the same file at
# 1.4.0 contains ZERO occurrences of `audience_project_id` — checked against both tags on
# 2026-12-01. CRAF'd was given its own project so that a partner key cannot reach FAO's
# data, which means on 1.4.0 this launcher cannot deliver to CRAF'd at all: it would write
# into the old shared project while views-crafdapi reads the new one and goes on serving
# 503. This is the views-models half of views-postprocessing#327.
#
# ⚠️ One behaviour change reaches BOTH legs. `region` is now a mandatory launch-config key,
# asserted before any store call (`crafd/managers/crafd.py:274`,
# `unfao/managers/unfao.py:254`), and it must name a coverage this delivery recognises —
# `{"land_gaul", "africa_me_legacy"}` at `delivery/coverage.py:67`. Both deliveries here
# already declare `coverage = "land_gaul"` (`deliveries/un_crafd.py:279`,
# `deliveries/un_fao.py:44`), which is where `config_meta["region"]` derives from, so the
# key is satisfied today — verified on this side rather than taken on trust. A missing or
# unrecognised region used to select "check nothing" on both coverage gates and report
# itself as supported (views-postprocessing register C-113); it now refuses.
#
# ⛔ ONE DEFECT SURVIVES IN 1.5.0, and it is an operator hazard rather than a code one. At
# `crafd/managers/crafd.py:123` the manager re-reads `APPWRITE_CRAFD_PUBLISHER_API_KEY`
# RAW: the project id it uses is the stripped return value, the credential is not stripped.
# A key stored with a trailing newline therefore passes every check and enters the auth
# header unchanged, failing as a 401 AFTER the whole read and transform has run. So place
# that key with `printf '%s'`, never `echo`. Fixed on views-postprocessing `development`
# (their #368, commit e710b30) but carried by no tag, so there is nothing to pin yet, and
# cutting a 1.5.1 is their maintainer's call, not ours.
#
# The environment this tag requires, asserted together at `crafd/managers/crafd.py:104`:
# APPWRITE_ENDPOINT, APPWRITE_DATASTORE_{PROJECT_ID,API_KEY},
# APPWRITE_CRAFD_{PROJECT_ID,PUBLISHER_API_KEY,BUCKET_ID,BUCKET_NAME,COLLECTION_ID,
# COLLECTION_NAME} and APPWRITE_METADATA_DATABASE_{ID,NAME}.
#
# ⭐ ALL FIVE `APPWRITE_CRAFD_*` COORDINATES ALREADY RESOLVE. Do not go looking for a
# missing one, and do not ask the operator for it. `tools/credentials/registry_to_env.py`
# emits EVERY `[connection.*]` and `[target.*]` row in views-appwrite's
# `docs/ADRs/platform/coordinate_registry.toml` generically, by iterating the registry —
# so no coordinate name appears in this repository's source at all, and a `git grep` for
# one finds nothing whether it works or not. Run the reader instead:
#
#   python tools/credentials/registry_to_env.py <path-to>/coordinate_registry.toml \
#     | grep -E '^APPWRITE_CRAFD' | sed -E 's/=.*/= <value present>/'
#
# Measured 2026-12-01: PROJECT_ID, BUCKET_ID, BUCKET_NAME, COLLECTION_ID and
# COLLECTION_NAME all carry values. ⚠️ An earlier version of THIS comment claimed
# `APPWRITE_CRAFD_BUCKET_NAME` was "emitted nowhere in this repository" and called it a gap
# that would stop a delivery. That was a `git grep` for the literal name mistaken for a
# measurement of the environment, and it was wrong. The registry has carried the row since
# v1.4.0 (2026-08-02), value "CRAFD Bucket". Corrected rather than deleted, because asking
# the operator to supply something the registry already provides is a cost this platform
# has now paid more than once.
#
# Only the SECRET half needs a human: `APPWRITE_CRAFD_PUBLISHER_API_KEY` is a key, not a
# coordinate, so it is carried by `platform_env.sh`'s optional-secret list (#755) and
# placed by the operator — with `printf '%s'`, per the paragraph above.
VIEWS_POSTPROCESSING_PIN="1.5.0"

script_path=$(dirname "$(realpath "$0")")
# shellcheck source=../../tools/launcher/postprocessor.sh
. "$( cd "$script_path/../../" >/dev/null 2>&1 && pwd )/tools/launcher/postprocessor.sh"

postprocessor_launch "$@"
