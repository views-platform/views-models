#!/usr/bin/env bash
# The UN FAO delivery launcher.
#
# The delivery protocol lives in tools/launcher/postprocessor.sh (ADR-022) — registry
# first, then conda, then the #294 capability assertion, then the environment. This file
# carries only what is genuinely FAO's: which conda environment, and which
# views-postprocessing build.

# Shared with un_crafd: both install the same package into the same prefix.
POSTPROCESSOR_ENV_NAME="views-postprocessing"

# An immutable tag, not a branch (#364). Two reasons, both about the FAO delivery:
#
#   1. `main` moved on 2026-08-13 at 06:33, hours before a live delivery. A pin that can
#      change between reading it and running it is not a pin.
#   2. Tag 1.1.0 is the first merged build carrying views-postprocessing#222 — the C-79
#      fix, `if success is not True:` replacing `if success is False:`. The old form is
#      fail-OPEN: a None result passes as success, leaving an orphan in the partner bucket
#      with no metadata document, invisible to both consumer APIs, while the run exits 0.
#      That is not hypothetical — it happened here at 19:41 on 2026-07-27 (see
#      logs/views_pipeline_ERROR.log, and register C-135).
#   3. Moved to 1.1.1 on 2026-08-24 (#403). 1.1.0 carries views-postprocessing#268: the
#      store port's `download` chains `.get()` onto an unvalidated result, so a result
#      whose `data` is present-and-null raises AttributeError three frames away, naming
#      neither the file_id nor the fact that a download failed. It killed the first
#      un_crafd delivery on 2026-08-13 and is byte-identical here — it has simply not
#      fired on this leg yet. 1.1.1 refuses and names what it got. Both launchers moved
#      together: they share one prefix, so moving one alone is not a fix (C-139).
#
# `tools/launcher/postprocessor.sh` does NOT check that the install succeeded (no set -e,
# no `|| return 1` on the pip line). A failed install silently leaves the previously
# installed build in place, and the #294 capability assertion still passes because that
# build also has contract/wire. So verify the installed build, do not infer it:
#
#   python -c "import views_postprocessing, pathlib; \
#     print(pathlib.Path(views_postprocessing.__file__).parent / 'unfao/managers/unfao.py')"
#   grep -n 'success is not True' <that path>
#
#   4. Moved to 1.4.0 on 2026-09-29 (#439). 1.1.1's findability guard checked TWO artefacts
#      — the manifest and the historical leg — out of the 110 a run uploads, and resolved
#      them by a returned file id rather than by name. On 2026-09-29 the first-ever FAO
#      delivery uploaded 109 of 110 objects, logged "Postprocessor Run Completed", fired a
#      success alert, and was refused by views-faoapi: the GAUL sidecar's bytes matched the
#      previous run's, the content-addressed store declined a second copy, and the uploader
#      returned a real file id for the WRONG file. The manifest then named a file that did
#      not exist. 1.4.0 carries views-postprocessing#314 — every artefact verified BY NAME,
#      order-independent — and #315, which derives the port's documented datastore contract
#      from source so the prose cannot drift from the code.
#
#      The producer half of that defect is views-pipeline-core#552, shipped in 3.3.4 and
#      reached from PyPI. This pin is the OTHER half and is reached from a git tag, which is
#      why "is the fix released?" had two different correct answers and this line was missed.
#
#      Verify this one the same way, by what it refuses rather than what it claims:
#
#        grep -rn 'DeliveryNotFindableError' <views_postprocessing path>/delivery/findability.py
#
#      Expect a behaviour change: a delivery that previously completed can now STOP. 1.4.0
#      adds two refusal situations and no new exception types.
#
#   5. Moved to 1.5.0 on 2026-12-01 (#757). **FAO asks for nothing in this move.** It is
#      made for CRAF'd, which cannot deliver at all below 1.5.0: that tag is the first
#      build able to write into a second Appwrite project, and 1.4.0's
#      `crafd/managers/crafd.py` contains zero occurrences of `audience_project_id`
#      (checked against both tags on 2026-12-01). FAO comes along because both launchers
#      install into one prefix, and items 3 and 4 above are the record of what happens
#      when only one of them moves (C-139).
#
#      Expect one behaviour change that can STOP a run: `region` is now a mandatory
#      launch-config key, asserted at `unfao/managers/unfao.py:254` before any store call,
#      and it must name a coverage this delivery recognises — `{"land_gaul",
#      "africa_me_legacy"}` at `delivery/coverage.py:67`. `deliveries/un_fao.py:44`
#      declares `coverage = "land_gaul"`, which is where `config_meta["region"]` derives
#      from, so the key is satisfied today; verified here rather than taken on trust. A
#      missing or unrecognised region previously selected "check nothing" on both coverage
#      gates and reported itself as supported (views-postprocessing register C-113).
#
#      ⭐ The change FAO does benefit from, and the reason 1.4.0 is now listed as
#      deficient in `tests/test_launcher_pin_safety.py`: `delivery/draws.py` at 1.5.0
#      refuses an EMPTY draws array (`if arr.shape[0] == 0`, their line 111). At 1.4.0
#      there is no such check and an empty payload falls through to the draw-degeneracy
#      check, where `np.any(...)` over an empty array is False — so it passes. An empty
#      delivery that reports success is the C-135 shape this file already carries two
#      paragraphs about, and it was reachable on this leg.
#
#      Two further differences move no number on a healthy run. The minimum sample count
#      moved from a literal `2` inside `delivery/draws.py` to each product's own `S_MIN`,
#      and both products still declare 2, so no floor rises today. The `land_gaul` cell
#      target is unchanged at 64,742 with the same 76-cell exclusion manifest.
#
#      Verify this one by what it refuses, as with 1.4.0:
#
#        grep -n 'arr.shape\[0\] == 0' <views_postprocessing path>/delivery/draws.py
#
#   6. Moved to 1.5.2 on 2026-12-16 (#817). **This move is made for FAO, and only this
#      launcher makes it.** 1.5.2 (tag on views-postprocessing main, 306c400) carries the
#      GAUL lookup FAO has today plus four exception cells (views-postprocessing#385, its
#      `docs/fao_exception_cells.md` and `data/gaul_lookup_exceptions.csv`): cell 174669
#      goes from Israel to Palestine / Gaza Strip, and cells 175108, 176526 and 176527 go
#      from the United States to Mexico. Each holds, by area, mostly the first country and,
#      by recorded deaths, almost only the second. Every other label is unchanged. The
#      maintainer chose this on 2026-12-16 for this delivery; the lookup rebuilt on
#      views-datafactory's corrected labels comes in a later one.
#
#      `postprocessors/un_crafd/run.sh` stays on 1.5.0 on purpose. The exception cells
#      live in the one lookup file both products read, so moving CRAF'd would relabel its
#      delivery too, and nobody has decided that. The two launchers still install into one
#      prefix (item 5, C-139); what makes a split pin safe now is that the shared body
#      installs this pin on every run and aborts if the installed ref is not the pin
#      (#385). A CRAF'd run in between downgrades the prefix; the next FAO run puts 1.5.2
#      back or stops.
#
#      Verify this one by what it carries:
#
#        python -c "import views_postprocessing, pathlib; \
#          print((pathlib.Path(views_postprocessing.__file__).parent / 'data/gaul_lookup_exceptions.csv').read_text())"
#   7. Moved to 1.6.0 on 2026-12-23 (views-datafactory#841, plan step 8; the maintainer's
#      word that every part uses the newest version it can). 1.6.0 uploads two more files
#      beside the per-cell history: recorded deaths per country and per province, copied
#      from the data factory's reference set (views-postprocessing#384). It refuses before
#      any upload when the history does not end at the store's last complete month, when
#      the store's files name different builds, or when the tables are incomplete. It
#      needs views-pipeline-core >=3.7.0. The GAUL exception lookup of item 6 is
#      unchanged from 1.5.2 (no difference in data/gaul_lookup_exceptions.csv).
#   8. Moved to 1.6.1 for the December 2026 delivery (the maintainer's decision of
#      2026-12-26, relayed by the views-datafactory session). 1.6.1 (annotated tag on
#      views-postprocessing main, 8110865) changes only the upload order. It uploads the
#      country table, the admin-1 table, the per-cell history, the 108 forecast files, the
#      sidecar, and the run manifest last. A refused upload raises one TornRunError that
#      names every object already stored. The staged files are unchanged: byte-identical
#      except two table file names in the per-cell file's metadata (as relayed; the diff
#      1.6.0..1.6.1 touches contract/history_tables.py, contract/wire/sink.py,
#      unfao/managers/unfao.py and tests). It still needs views-pipeline-core >=3.7.0,<4.0.0.
VIEWS_POSTPROCESSING_PIN="1.6.1"

script_path=$(dirname "$(realpath "$0")")
# shellcheck source=../../tools/launcher/postprocessor.sh
. "$( cd "$script_path/../../" >/dev/null 2>&1 && pwd )/tools/launcher/postprocessor.sh"

postprocessor_launch "$@"
