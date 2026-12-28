# Completing a session faster, round two

[Český přehled výsledků a příkazy pro zopakování](second-pass-cs.md)

The starting point is `6439e768733058a52e22dc31956e342161cf8e50`, the merge of #44.
The previous report's historical default is **not** this baseline. From a full checkout,
use the same dev Python for both versions. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS
to 1. In PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base='6439e768733058a52e22dc31956e342161cf8e50'
function Measure-Session { .venv/Scripts/python.exe scripts/measure_workflows.py --base $base --head HEAD @args }
```

## Decision log before product edits

Exploration only, one observation per workflow on a shared Windows host, no time claims.
Repeat with `Measure-Session CASE --solo --pairs 1`. The old startup, analysis, agent,
preview, jam and release probes used `--held`. No telemetry is available. Frequency is an
assumption about the type of session described, not a population estimate.

|Rank|Opportunity and evidence on unmodified main|Expected payoff, reach, uncertainty and cost|
|---:|---|---|
|1|Wrong edit. Five malformed direct calls staged changes in five cases (`guard`, stubbed writes), including a lost note filter. Clear then add can lose the whole score if one insertion fails.|Prevent unintended edits, potentially a whole part. High confidence, small. Flat clients and all replacement tools respectively.|
|2|A second client can queue an extra edit during confirmation. A changed plugin layout can reuse cached controls under the same name and count. Failed reads can invent zero.|Prevent applying unapproved work or moving the wrong knob. High cost of failure, medium complexity. Shared transactions and sound design.|
|3|Named tracks after five idle seconds. Freshness check suppresses the wake on wake-only FL. Two names read the same list twice.|Remove a failed call and manual lookup on resumption. Common in conversation, high confidence. Guard ambiguity.|
|4|Saved project transaction (`edit`), 2489 ms. Reading a tiny project requests 268,444,422 bytes of Python allocations. Repeated reads in parser, builder and diff.|Hundreds of ms per preview/commit/rollback, widespread on Windows. High confidence, small. Keep the ceiling and check for growth.|
|5|Protect a mix. `checkpoint` takes 10 exchanges, 729 ms for 4 inserts with 8 FX. `patch` takes 8, 672 ms. Repeated before edits and on verification.|Save several round trips per safeguard. Medium cost. Bound callback work, no cached live values or grouped writes.|
|6|Default 8-bar `sketch`, 4239 ms through first WAV, 714/1441 ms for two further previews. Repeated remainder and unused full diagnostics.|~100–300 ms per audition. Medium risk, require identical WAV and audit.|
|7|Optional DnB. `preview --held` 3414 ms after first loop. Full-track temporary arrays in delays, clipping, peak reduction and section analysis. Jam drops whole-file analysis from its response.|Potential seconds over five revisions, applies to opt-in users. Medium complexity, exact PCM required.|
|8|Context and search. `requests` 5/21 eligible first results, 10/21 top three, 280619 B for 24 searches. Prior independent set 8/18. Full cached score 384523 B (`agent --held`).|Every agent. Compact redundant formatting cheaply. Ranking changes high risk after eight rounds of regressions in #44.|
|9|Start and search. `startup` 7668 + 511 ms, another process 4343 + 523 ms. Includes SDK imports. Empty lists build an unused index.|Once per connection. Medium potential, low confidence under variable import load. Avoid shifting work to the first real call.|
|10|Cold analysis 1573 ms, EQ plan 521 ms, critique 1617 ms. Two masters 2029 ms. Jam take 582 ms.|Reuse work within an operation if possible. Avoid stale file caches or losing written-file validation. Moderate to high complexity.|
|11|Installation 395 ms. Partial MIDI setup can be reported as success. Idle wake deadline remains a separate hypothesis.|Setup failures costly but infrequent. Avoid changing MIDI settings or relaxing readiness checks.|
|12|Developer timing tests and CI.|Limited direct impact. Keep existing budgets intact, focus on product bottlenecks.|

**Rules fixed before comparison.** Seven alternating fresh-process pairs per timing claim.
At least 15% AND 50 ms lower median, non-overlapping inclusive IQRs and at least
6/7 paired wins. Extend noisy series to 13 pairs (at least 11 wins, include the first
seven). No inference about tails from seven samples. Three pairs for deterministic
sizes or counts. Require 20% fewer serialized bytes or actual text tokens with the
same parsed data, or one fewer whole exchange. For safety require zero unintended
dispatches in the reproducer, correct recovery and no lost valid controls. For ranking
require +20 percentage points on unseen first choices and no lost correct old controls.
No choosing the benchmark cohort after the comparison. A better rank alone cannot
prove that an agent completed the task.

`edit` times inspect, queue four edits, preview, commit, verify and roll back exactly.
It supplies a fixed clean changed-flag callback. No FL process detection is timed.
`sketch` uses synthesized sounds, then repeats the preview at 22.05 and 44.1 kHz.
`revisions` creates a Jam, auditions the first part, makes five level edits and hears
each, then builds and parses the project. Compare file hashes, numeric reports and
edits, removing temporary paths and timing fields. `requests` checks advertised router
actions via an in-process MCP client. Cases requiring clarification have no single
right first tool and stay outside that denominator.

`checkpoint` and `patch` read a disposable FL project only. Load a default Fruity
Parametric EQ 2 then Fruity Limiter on each of inserts 1–4, no other FX there. Use
one FL process with the matching bridge. Wait for loading to finish. Both scenarios
ping before timing and write snapshots only to isolated temporary storage. Process
CPU includes fixture construction and imports after worker entry, peak working set
covers the entire worker. Neither includes FL itself or the stdio child in startup.


## Reproduce the comparisons

Use the PowerShell function at the top. Start at the repository root in the dev
environment with audio extras available. This run used Windows 11 build 26300,
Python 3.12.10, MCP 2.3.0, Pydantic 2.13.3, NumPy 2.4.4, SciPy 1.17.1 and
soundfile 0.13.1. MIDI and audio fixtures are synthetic. No model downloads.
For token columns only, point `FLMCP_BENCH_TOKENIZER` at an existing installation
directory of tiktoken 0.14.0 with the o200k_base encoding available. Counting runs
after the timed interval. Counts cover text blocks individually, excluding client
wrapping, schemas, requests and any duplicate structured data. Wire sizes use
the SDK's serialized result excluding nulls, without transport framing.

```powershell
Measure-Session edit
Measure-Session edit --held
Measure-Session sketch --previous f3090c8
Measure-Session sketch --held
Measure-Session sketch-fallback --pairs 13
Measure-Session preview
Measure-Session preview --held --previous 59b1e47
Measure-Session revisions --previous 59b1e47
Measure-Session revisions --pairs 13
Measure-Session revisions --held
Measure-Session analysis --held
Measure-Session catalog --previous ecfcaea
Measure-Session catalog --held --pairs 13
Measure-Session requests --previous ecfcaea --pairs 13
Measure-Session startup --pairs 13
Measure-Session agent --held --pairs 3
Measure-Session requests --held --pairs 3
Measure-Session trace --pairs 3
Measure-Session guard --pairs 3
.venv/Scripts/python.exe scripts/check_session_regressions.py
.venv/Scripts/python.exe scripts/check_session_regressions.py --followup
.venv/Scripts/python.exe scripts/check_session_regressions.py --tx-history
.venv/Scripts/python.exe scripts/check_session_regressions.py --bounds
.venv/Scripts/python.exe scripts/check_session_regressions.py --slots
.venv/Scripts/python.exe scripts/check_session_regressions.py --writes
.venv/Scripts/python.exe scripts/check_session_regressions.py --recovery
.venv/Scripts/python.exe scripts/check_session_regressions.py --display
.venv/Scripts/python.exe scripts/check_session_regressions.py --readback
.venv/Scripts/python.exe scripts/check_session_regressions.py --progress
.venv/Scripts/python.exe scripts/check_session_regressions.py --presentation
.venv/Scripts/python.exe scripts/check_session_regressions.py --units
.venv/Scripts/python.exe scripts/check_session_regressions.py --semantic
.venv/Scripts/python.exe scripts/check_session_regressions.py --capture
.venv/Scripts/python.exe scripts/check_session_regressions.py --builtin-eq
.venv/Scripts/python.exe scripts/check_session_regressions.py --probes
.venv/Scripts/python.exe scripts/check_session_regressions.py --precision
.venv/Scripts/python.exe scripts/check_session_regressions.py --normalized
.venv/Scripts/python.exe scripts/check_session_regressions.py --layout
.venv/Scripts/python.exe scripts/check_session_regressions.py --limiter
.venv/Scripts/python.exe scripts/check_session_regressions.py --pitcher
.venv/Scripts/python.exe scripts/check_session_regressions.py --speed
.venv/Scripts/python.exe scripts/check_session_regressions.py --exact
.venv/Scripts/python.exe scripts/check_session_regressions.py --design-rollback
.venv/Scripts/python.exe scripts/check_session_regressions.py --coupled
.venv/Scripts/python.exe scripts/check_session_regressions.py --ceiling
.venv/Scripts/python.exe scripts/check_session_regressions.py --dispatch
.venv/Scripts/python.exe scripts/check_session_regressions.py --master-layout
.venv/Scripts/python.exe scripts/check_session_regressions.py --publication
.venv/Scripts/python.exe scripts/check_session_regressions.py --variation-reset
.venv/Scripts/python.exe scripts/check_session_regressions.py --callback
.venv/Scripts/python.exe scripts/check_session_regressions.py --getters
.venv/Scripts/python.exe scripts/check_session_regressions.py --sparse
.venv/Scripts/python.exe scripts/check_session_regressions.py --eq-read
.venv/Scripts/python.exe scripts/check_session_regressions.py --adapters
.venv/Scripts/python.exe scripts/check_session_regressions.py --fit-slots
.venv/Scripts/python.exe scripts/check_session_regressions.py --page-formats
.venv/Scripts/python.exe scripts/check_session_regressions.py --limiter-pages
.venv/Scripts/python.exe scripts/check_session_regressions.py --iterations
.venv/Scripts/python.exe scripts/check_session_regressions.py --adapter-contracts
.venv/Scripts/python.exe scripts/check_session_regressions.py --count-rpc
.venv/Scripts/python.exe scripts/check_session_regressions.py --mix-scope
.venv/Scripts/python.exe scripts/check_session_regressions.py --best-scope
.venv/Scripts/python.exe scripts/check_session_regressions.py --eq-refusal
.venv/Scripts/python.exe scripts/check_session_regressions.py --unrelated-fx
.venv/Scripts/python.exe scripts/check_session_regressions.py --track-refusal
.venv/Scripts/python.exe scripts/check_sdist_tests.py
.venv/Scripts/python.exe scripts/check_long_queries.py
.venv/Scripts/python.exe scripts/session_report.py
```

With a single disposable Windows FL project as described above, named
`PassTwoBench.flp` from the Basic template with channel 0 named 808 Kick and
track 1 named Insert 1, use the commands below. Both live check scripts and
`roundtrip` **write** to that project. Leave the Piano Roll request queue empty. The direct script
checks the title and PID before acting. Add a stock 3x Osc as channel 4 to the
Basic template for the synth checks. These trigger test notes and request
FL-only process capture. The suite leaves empty pattern slots. Never run on a working song.
Run `--mix` last, with the Master and insert 5 empty. It loads Fruity Limiter
and Pitcher, modifies and restores controls and leaves those effects loaded.
Discard the scratch session after testing. No Pitcher license or plugin is
installed by the script.

```powershell
Measure-Session idle --pairs 3
Measure-Session checkpoint
Measure-Session checkpoint --held
Measure-Session patch
Measure-Session patch --previous f3090c8
Measure-Session patch --held
Measure-Session patch --previous 3a85511
Measure-Session patch --held --previous 3a85511
Measure-Session patch --previous 64fb7f8
Measure-Session patch --held --previous 64fb7f8
Measure-Session map --pairs 13 --previous 8c1fd97
Measure-Session map --held --pairs 13 --previous 8c1fd97
Measure-Session patch --previous 8c1fd97
Measure-Session patch --held --previous 8c1fd97
Measure-Session checkpoint --previous 8c1fd97
Measure-Session checkpoint --held --previous 8c1fd97
$owned = Get-Process FL64
.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --builtin-eq
.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --synth 4
Measure-Session checkpoint --previous 6af2de7
Measure-Session checkpoint --held --previous 6af2de7
Measure-Session roundtrip --scratch-pid $owned.Id --previous 6af2de7 --pairs 13
Measure-Session roundtrip --scratch-pid $owned.Id --previous 6af2de7 --held --pairs 3
Measure-Session checkpoint --previous 18d2c03
Measure-Session checkpoint --held --previous 18d2c03
Measure-Session roundtrip --scratch-pid $owned.Id --previous 18d2c03 --pairs 13
Measure-Session roundtrip --scratch-pid $owned.Id --previous 18d2c03 --held --pairs 3
Measure-Session roundtrip --scratch-pid $owned.Id --previous f2b4ca0 --pairs 13
Measure-Session roundtrip --scratch-pid $owned.Id --previous f2b4ca0 --held --pairs 3
Measure-Session checkpoint --previous ecef5bc
Measure-Session checkpoint --held --previous ecef5bc
Measure-Session roundtrip --scratch-pid $owned.Id --previous ecef5bc --pairs 13
Measure-Session roundtrip --scratch-pid $owned.Id --previous ecef5bc --held --pairs 3
Measure-Session patch --previous ecef5bc
Measure-Session patch --held --previous ecef5bc
Measure-Session map --pairs 13 --previous ecef5bc
Measure-Session map --held --pairs 13 --previous ecef5bc
Measure-Session patch --pairs 3 --previous d4c0266
Measure-Session patch --held --pairs 3 --previous d4c0266
Measure-Session map --pairs 3 --previous d4c0266
Measure-Session map --held --pairs 3 --previous d4c0266
Measure-Session checkpoint --previous 22e7d32
Measure-Session checkpoint --held --previous 22e7d32
Measure-Session patch --previous 22e7d32
Measure-Session patch --held --previous 22e7d32
Measure-Session map --pairs 13 --previous 22e7d32
Measure-Session map --held --pairs 13 --previous 22e7d32
Measure-Session roundtrip --scratch-pid $owned.Id --previous 22e7d32 --pairs 13
Measure-Session roundtrip --scratch-pid $owned.Id --previous 22e7d32 --held --pairs 3
Measure-Session patch --previous 5ab853e
Measure-Session patch --held --previous 5ab853e
Measure-Session roundtrip --scratch-pid $owned.Id --previous 5ab853e --pairs 13
Measure-Session roundtrip --scratch-pid $owned.Id --previous 5ab853e --held --pairs 3
Measure-Session patch --head 32f9fa8 --previous 2ec9f5b
Measure-Session patch --head 32f9fa8 --previous 2ec9f5b --held
Measure-Session map --head 32f9fa8 --previous 2ec9f5b --pairs 13
Measure-Session map --head 32f9fa8 --previous 2ec9f5b --pairs 13 --held
Measure-Session roundtrip --head 32f9fa8 --previous 2ec9f5b --scratch-pid $owned.Id --pairs 13
Measure-Session roundtrip --head 32f9fa8 --previous 2ec9f5b --scratch-pid $owned.Id --held --pairs 3
foreach ($case in 'checkpoint','patch') {
    Measure-Session $case --head 4c5e12e --previous 231ee69
    Measure-Session $case --head 4c5e12e --previous 231ee69 --held
}
Measure-Session map --head 4c5e12e --previous 231ee69 --pairs 13
Measure-Session map --head 4c5e12e --previous 231ee69 --pairs 13 --held
Measure-Session roundtrip --head 4c5e12e --previous 231ee69 --scratch-pid $owned.Id --pairs 13
Measure-Session roundtrip --head 4c5e12e --previous 231ee69 --scratch-pid $owned.Id --held --pairs 3
foreach ($case in 'checkpoint','patch') {
    Measure-Session $case --head 611f223 --previous 2e62a72
    Measure-Session $case --head 611f223 --previous 2e62a72 --held
}
Measure-Session map --head 611f223 --previous 2e62a72 --pairs 13
Measure-Session map --head 611f223 --previous 2e62a72 --pairs 13 --held
Measure-Session roundtrip --head 611f223 --previous 2e62a72 --scratch-pid $owned.Id --pairs 13
Measure-Session roundtrip --head 611f223 --previous 2e62a72 --scratch-pid $owned.Id --held --pairs 3
foreach ($case in 'checkpoint','patch') {
    Measure-Session $case --head 66522e3 --previous 0d75b85
    Measure-Session $case --head 66522e3 --previous 0d75b85 --held
}
Measure-Session map --head 66522e3 --previous 0d75b85 --pairs 13
Measure-Session map --head 66522e3 --previous 0d75b85 --pairs 13 --held
Measure-Session roundtrip --head 66522e3 --previous 0d75b85 --scratch-pid $owned.Id --pairs 13
Measure-Session roundtrip --head 66522e3 --previous 0d75b85 --scratch-pid $owned.Id --held --pairs 3
foreach ($case in 'checkpoint','patch') {
    Measure-Session $case --head aba5410 --previous ea8c09a
    Measure-Session $case --head aba5410 --previous ea8c09a --held
}
Measure-Session map --head aba5410 --previous ea8c09a --pairs 13
Measure-Session map --head aba5410 --previous ea8c09a --pairs 13 --held
Measure-Session roundtrip --head aba5410 --previous ea8c09a --scratch-pid $owned.Id --pairs 13
Measure-Session roundtrip --head aba5410 --previous ea8c09a --scratch-pid $owned.Id --held --pairs 3
.venv/Scripts/python.exe scripts/live_check.py --write --v11 --flp $pathToDisposableFlp
.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --mix
```

For fresh raw observations add `--json new.json` to a measurement. Use
`python scripts/session_report.py new.json` for the same calculations as the
[raw archive](../benchmarks/session-results.json). Without arguments the report
prints every recorded series, including CPU, memory, misses and comparisons
against the previous implementation. The lower count is the number of smaller
measurements, including for fields where larger is desirable. Checksums are in
the archive. To profile a pair set `FLMCP_BENCH_PROFILE=1` and use `--pairs 1`.
Profiling runs do not enter the timing results.

## What changed in a session

Times below are milliseconds, Q1 / median / Q3, inclusive quartiles. Each
row won all seven pairs, except the extended Jam, EQ round trip and control map comparisons
which each won 13/13.
These sessions overlap. Do not sum the rows or extrapolate to a population
of clients. The machine was shared
throughout. The strict gates and reporting of all observations matter more than
the last decimal place.

|Operation|#44|Candidate|Median change|What was checked|
|---|---:|---:|---:|---|
|Inspect, stage four changes, preview, commit, inspect and undo|824 / 863 / 929|235 / 260 / 301|−69.9%|Preview and rollback preserve original bytes, archive equals installed bytes|
|Same with the house fixture|1,039 / 1,337 / 1,548|300 / 312 / 365|−76.7%|Second arrangement and project size|
|Four-insert checkpoint, eight FX|353 / 354 / 370|168 / 169 / 171|−52.2%|10 → 4 bridge exchanges, same ordered data|
|Two-insert checkpoint|204 / 209 / 214|113 / 114 / 116|−45.1%|6 → 3 exchanges|
|Save EQ 2, reapply, read back and verify|492 / 531 / 563|288 / 325 / 359|−38.8%|13 → 7 exchanges, 36 values in both versions|
|Map EQ 2 controls, first and repeated call together|254 / 255 / 261|78 / 81 / 84|−68.2%|8 → 2 exchanges, 36 parameters|
|Map 3x Osc controls, first and repeated call together|275 / 278 / 281|117 / 123 / 130|−55.7%|8 → 2 exchanges, 114 parameters|
|Save EQ 2 patch|327 / 340 / 363|68 / 68 / 80|−79.9%|8 → 1 exchanges including labels, values and a layout checksum|
|Save Limiter patch|322 / 327 / 345|63 / 66 / 67|−79.7%|8 → 1 exchanges, different plugin|
|8 bars, dark trap, first WAV and two more auditions|3,257 / 3,338 / 3,579|2,562 / 2,630 / 2,681|−21.2%|Same complete WAVs, reports and levels|
|8 bars, house, same workflow|3,626 / 3,735 / 3,857|2,390 / 2,421 / 2,526|−35.2%|Same checks at both rates|
|Optional Jam, five changes, six auditions and project build, jump up|5,097 / 5,402 / 5,574|3,711 / 3,852 / 4,161|−28.7%|13 pairs. Six distinct loop hashes, section reports, final spec and parsed project match. One earlier seven-pair repeat missed, see below|
|Same with a roller|6,297 / 6,775 / 8,470|4,970 / 5,079 / 5,519|−25.0%|Different seed, also includes a 22.6 s baseline observation|
|Optional DnB preview after first loop, jump up|2,219 / 2,388 / 2,446|1,750 / 1,809 / 1,877|−24.2%|Full WAV and preview report|
|Same for roller, frozen rerun|2,294 / 2,390 / 2,696|1,776 / 1,992 / 2,292|−16.7%|Very narrow separation. Increment alone vs 59b1e47 missed the gate|
|Start in-process app, list tools, browse mixer and dispatch one stubbed edit|302 / 325 / 370|167 / 187 / 207|−42.3%|Same structured listing and bridge arguments. Python imports and FL response excluded|

The first 8-bar dark trap WAV alone took 1,970 → 1,650 ms (6/7). The three-audition
path improved against its immediate predecessor too (3,328 → 2,630 ms). In Jam the
changes alone took 3,885 → 2,643 ms in 13 pairs. In the first seven triples the
full jump up session took 5,269 ms on main, 5,036 ms after the earlier meter
work and 3,793 ms with both changes. No additional client calls or hidden
background processing. The mixer listing plus edit took 358 ms after text compaction
and 187 ms after removing needless indexing. If a keyword search intervenes, that
index still has to be built. There is no accepted speed claim for that longer path.

The map tests start after a ping with an empty classification cache. The first
EQ map took 167 → 43 ms and the second 90 → 38 ms. With 3x Osc those were
187 → 67 and 92 → 54 ms. The two responses match across all three versions,
including the cache hit flag and live values. In an earlier comparison with 8c1fd97 the change
saves a further exchange, 3 → 2 in total, but the paired session medians
151 → 116 and 175 → 158 ms miss the 50 ms threshold. The gains in the table
are for the whole PR. In this repeat the middle version 22e7d32 took
83 and 120 ms. Both plugins fit in one page each. For large plugins,
reading every label and display value can be slower than #44's sparse lookup.

The EQ round trip saves the current patch and reapplies it without an intervening
edit. Timing includes the separate live read, comparison at five decimal places
and exact match count, excluding the test harness PID check. The **restore alone**
took 166 [142–180] → 208 [179–227] ms, slower in 11 of 13 pairs. Checking
addresses after the first 32 controls costs an extra exchange. The complete
task at 5ab853e took 317 [301–340] ms. The precision change missed the
timing threshold versus that version. Median worker peak was 36.6 → 36.7 MiB
and CPU time was 141 → 109 ms. The separate direct test actually changes an EQ parameter and a
slot switch and requires the verified mixer restore to reverse both.

The 3x Osc run failed the original full-coverage assertion on #44. Ten controls
had no name. The diagnostic replay records coverage separately, checks each
saved value against FL, requires a complete candidate and compares the entire
live readback. In each of three repetitions #44 reapplied 104/114, 6af2de7
and 77d2a64 both 114/114. Total exchanges were 15 → 8 → 11. The three
extra reads guard batches two through four. Repeats through 2ea9fdd
matched 18d2c03 on all 114 controls and 11 exchanges. No speed comparison for different
work. The unchanged values of omitted controls do not prove they were restored.

The [first precision replay](../benchmarks/osc-recall-initial.txt) failed
the stable output assertion. The middle version wrote zero to unnamed control
40, whose fresh value was 3.725290298461914e-09. This affected later runs.
On a fresh stock 3x Osc, repeat with the b944029 driver and `--previous 5ab853e`
to reproduce the failure. The 37f71c0 driver records the entire starting vector,
compares it across all workers, records changes and resets any drift between
workers. These fixture calls are outside the exchange counts. Worker CPU
includes the reset. In each of three triples #44 skipped ten controls and
changed none, 5ab853e applied all 114 and changed one, and b944029 applied
all 114 and changed none. The number of saved values identical to the separate
readback was 68/104, 78/114 and 114/114. Keep the 3x Osc at its factory
settings before this comparison. Prior rounds that already wrote zero hid
the fault. This is a correctness comparison only.

### Safety and recovery

To repeat the targeted regressions in one PowerShell command, run

```powershell
foreach ($test in 'followup','tx-history','bounds','slots','writes','recovery','display','readback','progress','presentation','units','semantic','capture','builtin-eq','probes','precision','normalized','layout','limiter','pitcher','speed','exact','design-rollback','coupled','ceiling','dispatch','master-layout','publication','variation-reset','callback','getters','sparse','eq-read','adapters','fit-slots','page-formats','limiter-pages','iterations','adapter-contracts','count-rpc','mix-scope','best-scope','eq-refusal','unrelated-fx','track-refusal') { .venv/Scripts/python.exe scripts/check_session_regressions.py "--$test"; if ($LASTEXITCODE) { throw $test } }
```

Across 45 modes, #44 passes 189/1,000 and the candidate passes 1,000/1,000
after counting the two peer-append controls just once. The default 29 are already part of
`--followup`. Cases deliberately include failure conditions discovered
during review, multiple paths through shared code and positive controls.
Use them to verify behavior, not to predict real-world failure rates.

* Five distinct misspelled or unsupported top-level arguments to flat tools caused
  five unintended dispatches. All five now return a correction before dispatch.
  One corrected filtered edit was delivered on both versions. Three identical
  rounds with mocked writes. A direct live mute typo also left the insert unchanged.
* The archived source replay uses the same current assertions on both revisions.
  It passed 1/29 then 29/29. The one positive control is a successful score
  replacement. Three failed replacements (first insertion, second insertion and
  overflow) preserve the previous native notes. Peer appends at two different
  points require a fresh approval. Three rollback checks pin an approved HEAD
  or refuse a missing one. Three plugin checks cover moved labels and invalid
  cold/warm reads. Seven isolated setup simulations cover an absent port,
  pending registration, Windows and macOS settings errors, empty assignment,
  simultaneous failures and a port exception. Previously six reported success
  and one raised. All retain the file receipt and give a recovery action.
  Six more checks from review cover a failed assignment on just one installed
  version, a new role on a previously unmapped knob, three large or unnamed
  layouts and a swap of cutoff with master volume between planning and backup.
  Four post-save layout changes were accepted on 3a85511. Restore, morph
  (including its second input), variation recall and a mapped-only backup
  now reject these before undo or writes. A separate legacy fixture restores.
  The expanded `--followup` replay adds two variation cases, three design
  cases and an audition cleanup check. Across #44, 3a85511, 64fb7f8 and
  2edf74e the same 35 assertions passed 2, 25, 30 and 35 times, respectively.
  The cleanup case passed on #44 and failed on both intermediate revisions.
  Large layouts exercised indices #44 omitted. A failed assertion there can
  mean missing coverage or an incorrect rejection, not necessarily a wrong write.
  These are targeted regressions. They do not estimate the population error rate.
* The separate `--bounds` replay passed 1/9 on #44, 0/9 on 8c1fd97 and
  9/9 on 265b983. Four tests count the real bridge handlers' calls to stubbed
  FL getters. With one mapped knob, swapping 23 parameters for 16,385 between
  a count probe and the next callback caused 16,386 reads of each kind in
  that callback on 8c1fd97. The new path stops after 128. On #44 the warm
  path could read one value without checking any labels. The other five
  checks cover rejecting whitespace at capture (a regression since #44) and
  blocking restore and morph with missing identity, with or without a digest.
  Blank names in the live test's disposable snapshot were also rejected.
* On both #44 and 6af2de7, 0/8 strict checkpoint checks passed. All eight
  now reject a failed rack read and succeed when it recovers. The `--slots`
  replay runs the bridge from each revision with stub FL modules. The
  `--writes` replay passed 0/13 on both older versions and 13/13 on 77d2a64.
  Six cases swap the plugin or move a control after 32 writes, four change
  the target before the setter and three swap during the last capture.
  A failing baseline case can also mean the unnamed parameter was omitted.
  Stopping after a completed batch leaves earlier changes in place. Check
  the original instance and undo before retrying. No rollback onto a
  replacement. Identical names and layouts do not establish instance identity.
* The expanded `--recovery` replay passed 2/31 on #44, 3/31 on 18d2c03,
  30/31 on 40254b2 and 31/31 on 7f8f852. Ten cases cover unavailable slot
  controls. An unlinked FL control
  can return −1. Treating that as a valid bypass or gain could silence an
  effect. The refreshed bridge rejects it before conversion, and the server
  rejects out-of-range values on capture and restore. An old bridge or file
  that already converted −1 to false is indistinguishable from a genuine
  switch setting. Six cases cover ownership of temporary variation audio.
  An interrupted final capture left two stray WAVs, now zero. Registered
  output, explicit destinations, unrelated files and recovery patches stay.
  Fifteen cases exercise partial or missing setter replies. For a 65-control
  patch replaced after the undo point, four entry points used to report 32
  applied. They now report zero applied, 32 rejected and 33 unattempted.
  Missing replies are unconfirmed. A positive reply records the setter's
  acknowledgement, not an independent readback. There is no automatic retry.
  On live EQ 2, a deliberately wrong expected name at the setter produced
  zero applied, 32 rejected and four unsent. An independent read matched all
  36 values. Both successful 3x Osc variations retained their recordings.
  On 40254b2 a failure while preparing the console response after registration
  removed files the take records still referenced. The cleanup in 7f8f852
  checks the store directly. On live FL a simulated response failure left
  both newly registered WAVs intact. These were silent process captures.
* The separate `--display` test passed 0/9 on #44 and f2b4ca0 and 9/9 on
  0702aa0. Using stub FL APIs under the actual bridge, parameter 7 accepted
  a normalized value and then failed to format its display. On #44 all
  33 writes ran but the operation reported a failure. On f2b4ca0 only
  32 were set and 31 counted. The refreshed bridge returns the accepted
  value, a null display and a warning. Restore, morph, take recall and
  Console morph now apply all 33 exactly once. With an additional setter
  rejection on parameter 14 they report 31 accepted, one rejected and one
  unsent. Real-unit searches still require display text. With an older
  bridge the server cannot distinguish a failed setter from a failed
  display read. Check the original plugin before retrying.
  The live test simulated the warning in one successful response from
  FL. All 36 EQ setters ran once and the independent readback matched.
  The stock plugin did not itself throw a display error.
* `--readback` passed 9/13 on #44, 4/13 on ecef5bc, 10/13 on 835c70c
  and 13/13 on d09d7e5 after preserving runtime errors on a failed rollback.
  At ecef5bc a display failure at 0.8 blocked the required layout read for
  restoring a 0.2 patch. All four entry paths now allow a second restore
  of all 33 controls, as on #44. The numeric value and label remain mandatory.
  A simulated failure saving variation two now resets both controls. If the
  label disappears or the reset is rejected, the client sees both errors
  and the recovery snapshot name. These faults used actual handlers with
  stubbed FL APIs. Separately, a real EQ edit, snapshot and restore with
  display text removed from the live replies preserved all 36 values.
  In a second live check, a simulated storage failure on take two was
  followed by a real rejection of the reset by FL (intentionally wrong
  plugin expectation). The exception retained both errors and the saved
  baseline name. Explicit restore recovered all 114 synth controls.
* `--progress` passed 0/9 on both #44 and d4c0266, then 9/9 on f5db9b6.
  When a parameter label changes during the last audition, the agent now
  sees the backup name and the two acknowledged shaping writes or four
  variation writes. The message no longer denies earlier changes. These
  counts include acknowledged resets and do not imply a final value.
  On live 3x Osc, changing the label in the final reply after two real
  writes produced the correct recovery guidance. Manual restore matched
  the original 114 values.
* `--presentation` passed 4/15 on #44, 6/15 on d4c0266 and f5db9b6,
  then 15/15 on 4003e8a. A missing display or a change to percent text
  alone no longer blocks an edit. A real value drift from 0.2 to 0.20001
  does block it. Edit plans keep a transient map of full-precision values
  for matched controls. This costs a small per-operation allocation and
  adds no calls, stored fields or response payload. Two missing attachments
  produce two warnings. On live FL we simulated a display failure during
  backup and a missing file during each attachment attempt. Both edits
  succeeded, both warnings reached the caller and both takes remained.
* `--units` passed 4/16 on #44, 2/16 on 37ed74a and 16/16 on 6077b5e.
  A failed display on a readable normalized control could make an EQ fit
  assume zero dB. With a 2.5 dB limit, Band 7 moved from +6 to −2.5 dB.
  A flagged unit failure now costs one extra read of that slot. A persistent
  failure or transport exception stops the edit. At 6077b5e absent controls
  or unrecognized displays without an error still used defaults. With
  real stock effects, suppressing the first displayed level in the returned
  data led to +3.5 dB and suppressing both left +6 dB, with and without
  calibrated widths. Each trial restored and compared the mixer checkpoint.
* `--semantic` passed 2/12 on #44 and 37ed74a, 10/12 on 278f3cc and
  12/12 on 43edcc5. Semantic shaping now spends an extra exchange per
  31 acknowledged normalized controls to verify the result. A write echo
  of 0.8 with a simulated stepped control settling at 0.75 was correctly
  reported as unverified. A first live run also reported a false negative.
  EQ 2 stored 0.8000030517578125 for 0.8. Five other frequencies all landed
  on the nearest 1/65536 step. The check now accepts that exact step or an
  absolute difference within 0.000001. Adjacent steps and larger off-grid
  drift still fail. The caller receives the observed value to six decimals.
  This tolerance applies only to post-write verification. Pre-edit checks
  still compare original values at full precision.
* `--capture` passed 0/6 on #44 and 37ed74a and 6/6 on 278f3cc.
  With the second WAV held open under Windows, the actual MCP response
  preserved the interrupted capture, both writes and the recovery patch.
  A cleanup failure logs the filename. A locked file can remain on disk.
  The test releases the handle and removes its file. Losing both recordings
  at note-off now produces two warnings even before attachment construction.
* The full live suite at 43edcc5 returned 10 Hz for an 880 Hz built-in EQ
  edit (185 passed, one failed, one inapplicable). The handler was unchanged
  since #44. The separate `--builtin-eq` live check repeats ten targets twelve
  times on insert 1 and verifies the original band after restoration. Three
  writes stayed wrong on both subsequent reads. At zero-based positions
  61, 80 and 119 the requested frequencies were 50, 880 and 620 Hz.
  The observed values were 10, 16,000 and 16,000 Hz respectively.
  With the e4b1162 bridge in a fresh copy, all 120 reads were within 1 Hz
  (maximum error 0.342 Hz). These are repeated observations in two sessions,
  not independent failure rates. To repeat, deploy each bridge separately
  with FL closed and run the live command above on its own scratch project.
  A simulated partial refresh during the old frequency probes also left
  endpoint values, 0/9 passes on #44 and 43edcc5 against 9/9 on e4b1162.
  FL 26.2 now uses the calibrated inverse directly. The old synchronous
  curve search and normalized writes remain available on older versions.
* `--probes` passed 0/22 on #44, 1/22 on cf6d47f and 22/22 on 8be38a8.
  The assertions require explicit errors and accurate receipts as well as
  correct state. In the compact MCP case, #44 omitted a control after a
  display failure and never wrote to its replacement. At cf6d47f the newly
  readable control allowed 30 probes on a replacement plugin. Now the
  bridge refuses the first write and the server stops the stale plan. The
  bridge checks name, count and label for each probe and any attempted
  restore. This adds scalar getter calls within a callback, with no extra
  exchanges. A failed upper read left 1.0 at cf6d47f and now restores 0.2.
  A rejected restore reports both errors. The test uses simulated FL getters
  and real bridge handlers. In live EQ 2, three stale target checks refused
  writes. An incompatible request for milliseconds restored 632 Hz and a
  valid semantic edit read back 880 Hz.
* `--precision` passed 2/8 on #44, 4/8 on cf6d47f and 8/8 on bad1476.
  A manual move from 0.2 to 0.20001 during the first design audition
  still allowed 33 writes with the combined map or 31 using only the
  semantic map. Both now stop before backup and send zero writes.
  An unchanged high-precision value still allows design. Public map
  rounding is unchanged. For saved precision see `--exact`. In a live 3x Osc
  trial the requested step on filter cutoff rounded back to 1.0, so no
  actual change occurred. The harness blocked subsequent writes. The
  resonance envelope hold accepted the same step, 0.3041139434 to
  0.3040986613. With the audition replaced by this real edit and fixed
  features, design stopped and preserved it. The test restored the original.
* `--normalized` passed 2/34 on #44, 7/34 on 22e7d32 and 34/34 on
  2ea9fdd. The actual bridge handlers ran against simulated FL getters.
  At 22e7d32 a missing display and NaN normalized cutoff made a request
  for a brighter sound write 0.14. #44 skipped this control without an
  error. Now the agent sees a failure before undo. If only the display
  fails, 0.72 still moves to 0.86. Unnamed parameters returning −1 could
  also enter a backup. Reject values outside the normalized range during
  capture and before applying saved patches, morph endpoints and mixer
  checkpoints. This can block an edit until the plugin returns valid data.
  An acknowledged edit cannot verify on an identically named replacement
  with a different parameter count. All checks use existing reads.
  The live test injected a null reading and a missing display in an actual
  EQ 2 response. The tool stopped before saving undo. It rejected a simulated
  −1 on patch and mixer capture, then rejected a patch file containing −1
  on restore and morph. The track still matched the pre-test state. A real
  cutoff write read back 0.8000030517578125. Changing only the reported count
  in that reply correctly left the write acknowledged and unverified. These
  are controlled faults, not observations of spontaneous invalid FL readings.
* `--layout` passed 3/31 on #44, 4/31 on 37ddc74 and 31/31 on bcd628e.
  The first 24 checks exercise the compact client and actual bridge handlers
  with simulated FL APIs. A renamed or newly appended parameter could become
  a better cutoff match during the first audition. The previously selected
  cutoff retained its name and value. The tool still wrote 0.82 to index 0
  even though the new map pointed elsewhere. This includes a regression
  with an unavailable display, where #44 did not write the control. Pin the
  count and ordered addresses and labels before the audition, including
  controls without a recognized role. Refuse changes before backup, undo
  or setters. Four more tests change the 2,049th label across both mapping
  paths, sound shaping and variation generation.
  The remaining three count reads up to the first audition, with the same
  tool and a simulated bridge. Both matchers now see one inventory. A valid
  sparse adapter still uses direct reads and checks the full list again
  during backup and restore. The cost is a layout digest and extra reads
  for those adapters. Native FL used one batch per 128 parameters.
  On a real 114-parameter 3x Osc the direct check injected a rename or
  addition only in the second reply, with simulated audition features.
  Both tests stopped before saving or writing. The two valid design
  iterations with real FL controls restored all 114 parameters.
* `--limiter` passed 13/27 on #44, 0/27 on 1d4a237 and 27/27 on 413b817.
  A successful checkpoint restore used to be followed by a second write
  from the rounded discovery result, even if the display or the original
  reading had failed. That write also ran on failed restores, including
  after a swap. Nine scenarios exercise the decision loop, an exception
  and the final safety rollback with the real checkpoint code. A changed
  layout now leaves the slot untouched and visible in the remaining diff.
  Comparing labels adds a linear pass during restore. The live `--mix`
  check forced the decision to lower the real Master ceiling from 0 to
  −1 dB and roll back. One guarded parameter write restored the checkpoint.
* `--pitcher` passed 1/28 on #44 and 413b817, then 28/28 on 4d10280.
  A successful display fallback used to let an ignored write pass as
  verified. Check the actual normalized value after the callback, including
  when the display fails. A failed matched control now fails the stage
  even if a sibling succeeded. Missing or ambiguous controls remain skipped.
  The checks include new receipt fields, invalid values and slot identity,
  so the difference does not count distinct ignored writes.
* The first strict comparison incorrectly rejected all five genuine
  Pitcher presets on FL 26.2.3. `--speed` passed 5/20 on #44, 15/20 on
  4d10280 and 20/20 on f71a08d. Pitcher's Correction Speed truncates
  to a multiple of 1/256 on that build. All 31 live readings matched,
  including both endpoints and 24 probes around six step boundaries.
  At targets 0.78, 0.55, 0.30, 0.12 and 0.03 the actual values were
  0.77734375, 0.546875, 0.296875, 0.1171875 and 0.02734375. The check
  accepts the exact step only on this control. The original targets are
  unchanged. The live script isolates this stage and control in the plan.
  All five calls verified. A suppressed setter left the actual value at
  1.0 instead of 0.55 and failed verification. Each run restored the
  insert and checked for remaining differences.
* `--exact` passed 0/25 on #44 and 5ab853e and 25/25 on b944029.
  Five layouts exercise ordinary and variation restore, equal values
  across a morph and both endpoints. These require the exact write as
  well as the final value. A skipped value fails even if it stays unchanged.
  The controls include two Pitcher settings without display text at capture,
  an unnamed control, index 1024 and a mapped-only backup. The vector now
  keeps the original numeric precision. A morph sends the exact endpoint,
  bypasses arithmetic for equal controls, and no longer rounds intermediate
  writes to four places. Old files still supply the numbers they stored.
  Precision lost when they were written cannot be recovered.
  The live `--mix` check on FL 26.2.3 also observed 199/256 and 7/256
  unchanged after two independent snapshots and a halfway morph. After a
  manual test write of 0.5 each restore returned exactly to its starting step.
* `--design-rollback` passed 0/18 on #44, 2/18 on 2ca3f1a and 18/18
  on 3f1e690. The compact MCP client exercises nine cases with and without
  display text. A stepped control at 77/256 received 0.3008 on #44 and
  happened to return to its original step. At 2ca3f1a the optimizer rounded
  its precise backup to 0.300781 and announced success at 76/256. The gate
  requires both the exact argument and the resulting setting. It includes
  a better intermediate audition, continuous values, interruptions, invalid
  readbacks, changed labels and ignored writes. The optimizer keeps the
  six-decimal grid for new proposals and retains actual values from the
  post-audition layout check. Quantization can therefore affect the next
  proposal. One extra inventory verifies a reset. Exact comparison may
  reject a drifting control. The error preserves the backup name.
  With fixed auditory features and live 3x Osc, all 114 values matched
  after an automatic 12-control rollback, before any manual recovery.
  Suppressing the reset while acknowledging it triggered an error.
  Both cases took eight batch calls each, excluding individual calls
  and the independent snapshots. Run the `--synth 4` check above.
* `--coupled` passed 2/10 on #44 and 77b125f (different cases), then 10/10
  on 234eec4. On 77b125f restoring cutoff moved resonance from 0.5 to 0.75
  after it had been excluded from the write list. Rollback now restores the
  attempted controls in order, even those already reading correctly. The same
  final scan checks every saved value, including linked knobs outside the write
  list. An unexpected movement fails verification without an extra write to
  that knob. Retaining the best readback costs one bounded parameter map.
  The live 3x Osc check also detected a simulated change outside the reset
  list in the final reply. All three live cases took eight batches each.
* `--ceiling` passed 3/12 on #44, 6/12 on 77b125f and 12/12 on d9170b1.
  Full mix recovery exercises the optimizer, its safety check and exception
  handling. A 2⁻²¹ residual around 0.5 could escape both the restore plan and
  verification at 77b125f. On #44 a second unconditional setter sometimes
  fixed the residual but could overwrite the precise checkpoint. These tests
  require a single guarded reset and accurate status. The ceiling uses the
  checkpoint's full precision in the existing plan and verification reads.
  Other fields and ordinary checkpoint comparisons keep their tolerance.
  The `--mix` check forced a real 0 to −1 to 0 dB round trip twice on FL
  26.2.3. Each reset issued one guarded write. In the second run, injecting
  the 2⁻²¹ residual into the verification reply produced an explicit failure.
  A separate live read confirmed the original value both times. Neither
  simulation implies that these stock plugins have the modeled fault.
* `--dispatch` passed 2/23 on #44, 7/23 on 6433d8e and 23/23 on 62ca03e.
  At 6433d8e a failed preflight could cause the first write during rollback.
  A cutoff reset to 0.25 moved a linked knob from 0.41 to 0.75. In another
  case it overwrote a manual change to 0.33. Both now leave the plugin alone.
  This first fix tracked batches at the entry to `call_batch`, too early
  for failures inside the transport. See `--publication` below. A failed
  check before the next batch cannot authorize writing it. This costs a set
  of indices per operation. During recovery a negative reading on an untouched
  control can be discarded during the identity check. Its label must match,
  every reset control must be readable, every target must be valid, and
  verification must read the entire patch exactly. A persistent failure
  prevents confirmation. Ordinary captures and manual restores still require
  valid readings. On 3x Osc, injecting −1 before the first write produced
  zero setter batches. Injecting it on an unrelated control after dispatch
  and during reset still allowed the 12 edited controls to return and all
  114 to verify. Repeat with the `--synth 4` live check.
* `--master-layout` passed 4/16 on #44, 6433d8e and 62ca03e, then 16/16
  on fa32c96. Renaming Drive to Gain previously allowed 30 setter calls
  and left a normalized ceiling of 0.3999500274658203 instead of 0.5. Both
  improving and worsening mix reports are covered. The first repair checked
  all labels but failed four additional negative-value tests. Convergence
  now checks the saved layout and requires readable values before probing.
  It reads one extra page per 128 parameters beyond 512 on the selected
  limiter for each full lookup. Semantic discovery keeps its 512-entry
  window. The `--mix` check simulated a changed sibling label in the live
  Fruity Limiter preflight. There were no probes or checkpoint differences.
  These checks cannot make separate callbacks atomic against manual edits.
* `--publication` passed 4/32 on #44, 8/32 on b3cc64a and 32/32 on c069988.
  The fixture routes setters through the real file client into an isolated
  directory and simulates FL responses with the bridge handlers. In one
  failure, only the compensating write was published. It changed an unrelated
  linked control from 0.41 to 0.75. In another it overwrote a manual 0.33
  with 0.25. A lock timeout, missing heartbeat, encoding error, denied
  replacement or acknowledged cancellation now excludes that request from
  recovery. An unconfirmed reply can still require resetting every setter.
  Cases include the single-call adapter and an unavailable display getter.
  On #44 some of those paths skipped the proposal or continued after the
  failure, so the counts include coverage and error handling. The normal
  path adds no exchange. `CommandNotRun` is local to the server. It wraps
  pre-publication errors as an RPC error, retaining the original cause.
* `--variation-reset` passed 5/21 on #44, 10/21 on b3cc64a and c069988,
  then 21/21 on e971c20. A temporarily invalid sibling prevented automatic
  recovery after a lost reply or failed snapshot. At b3cc64a the cutoff
  stayed at 0.1064 instead of 0.25. #44 restored the cutoff but also wrote
  to changed targets in other cases. Automatic recovery now checks addresses
  and reads the affected controls, even across sparse batches. It makes
  one extra full scan after a reset to detect missing writes, linked changes,
  a 2⁻²¹ residual or persistent invalid readings. No second reset follows.
  The ordinary snapshot and manual restore validation remain strict.
* `--callback` passed 1/30 on #44, 7/30 on 1430680 and 30/30 on 7a036e9.
  At 1430680 a refusal inside FL could trigger the only actual write.
  This undid a manual change from 0.25 to 0.33 and could move a linked
  knob from 0.41 to 0.75. The bridge now distinguishes a refusal before
  the setter from an exception inside it. The server keeps uncertain
  writes and earlier edits to the same knob. Six mixed-batch cases
  exercise a dispatch record absent from #44. Those are coverage gaps.
* `--getters` passed 1/21 on #44, 14/21 on 1430680 and 7a036e9, then
  21/21 on 1f5ce32. An untouched value getter throwing during the reset
  lost a readable label and left the cutoff at 0.1064. The recovery scan
  now requests every label but only the values being reset, up to 128
  absolute indices per page. It still rejects a missing name, a renamed
  neighbor or an unreadable target. Verification reads the entire patch
  and fails if the fault persists. The #44 storage path could already
  reset the cutoff in this example but lacked complete verification.
  Neither change adds a round trip. Both require a refreshed bridge.
* `--sparse` passed 4/18 on #44, 2/18 on 2ec9f5b and 18/18 on 32f9fa8.
  A direct read of cutoff 10 and unclassified knob 11 paired with an
  empty batch could lose the latter in the backup. A batch forwarding
  the two IDs could fail the whole save. Manual restore of knob 11
  from 0.75 to 0.41 went from 2/2 to 0/2 and back to 2/2. Automatic
  recovery must report the linked movement without writing an unrelated
  control. Other cases include 131 controls, later pages and changed IDs.
  For both adapter modes a client-side translation of a real 3x Osc in
  FL 26.2.3 preserved all 114 controls across save, restore and independent
  native readback. FL itself exposes consecutive indices.
* `--eq-read` passed 4/40 on #44, 2ec9f5b and 32f9fa8, then 40/40 on
  f181619. In the failing example the level getter failed on both the
  page and the fallback lookup, which silently omitted the control.
  At +6 dB, assuming zero could produce a target of −2.5 dB. The limit
  was 2.5 dB. The test exercises failed getters, unreadable units and
  positive controls through both readers with and without batching.
  Neither reader adds requests on a successful page. In FL, withholding
  the level from both responses, returning an empty string or returning
  unparseable text left +6 dB intact with widths on and off (6/6).
  Recovering a flagged display on retry permitted +3.5 dB (2/2).
  Before injection, 0.5 read 0 dB for all seven stock EQ levels, the
  limiter gain and its ceiling. Legacy adapters can omit displays at
  that neutral setting. We did not calibrate third-party EQs.
* `--adapters` passed 16/48 on #44, 21/48 on 231ee69 and 48/48 on
  d6dbcdc. The previous fix covered patch snapshots but the mixer took
  a different path. With an empty batch and good direct pages it could
  report success while leaving the cutoff at 0.86 instead of 0.25.
  Four checkpoint round trips passed 4 → 0 → 4, and eight direct-only
  scans passed 8 → 0 → 8. Separate tests check that a semantic write is
  followed by a matching independent value at the right position, and
  that a lost answer plus a throwing sibling getter still permits reset.
  #44 could restore the cutoff and echo a successful write, but lacked
  the required independent verification. We also exercise a second
  batch, another page, label changes and damaged inventories.
* `--fit-slots` passed 8/28 on both #44 and 231ee69 and 28/28 on
  4c5e12e. The real slot handler with stubbed FL getters could omit an
  occupied slot. The next scan found the effect and applied a plan
  calculated from zero, moving a +6 dB level to −2.5 dB or a −9 dB
  ceiling to −1.31 dB. The updated bridge uses strict slot reads.
  The one-step fit compares the selected slots when it reads live
  settings and again before committing, with no extra exchange.
  This still cannot detect two identical omissions on an old bridge
  or a manual change to the same knob after the scan.
* `--page-formats` passed 9/63 on #44, 13/63 on 2e62a72 and 63/63 on
  3f03c0e. All nine previously passing cases failed at 2e62a72, including
  three tests now restored verbatim from #44. A write to cutoff could
  succeed but return an error when the readback called the ID `index`.
  The same ID and count checks now cover capture, editing and readback.
  Without `total`, each page needs an extra count request. Native FL
  returns the count inline. Conflicting IDs or counts stop verification.
* `--limiter-pages` passed 3/24 on #44, 1/24 on 2e62a72 and 24/24 on
  58f8394. A valid 513th parameter on a limiter could block a full mix
  correction. Cases span 512, 513 and 641 parameters, both ID spellings,
  separate counts and a damaged final page. The ceiling search remains
  bounded at 512, with full layout verification for the selected effect.
* `--iterations` passed 4/12 on #44 and 2e62a72 and 12/12 on 611f223.
  The same omitted-slot issue predated this work in multi-step fitting.
  Every step now compares both selected slots with its own measurements
  using the existing scan. A failed slot check makes no compensating
  write. A successful adjustment from +6 dB and −9 dB ends at +3.5 dB
  and −6.5 dB with a 2.5 dB limit.
* `--adapter-contracts` passed 22/43 on #44, 17/43 on 0d75b85 and
  43/43 on 66522e3. Independent review found three regressions. A page
  with `count` could fail if the adapter did not implement the extra count
  request. The server now accepts an explicit unsupported-method response
  with a complete page, but rejects contradictory counts and transport
  failures. A verified normalized edit now reads the actual `display`
  alias instead of losing the text or trusting a stale setter reply.
  Checkpoints keep the original FX name including trailing whitespace.
  Tests include zero parameters, nonordinal IDs and a 513-control limiter.
* `--count-rpc` passed 16/36 on #44, 24/36 on ea8c09a and 36/36
  on aba5410. Independent review reproduced a page-count-only adapter
  failing when the real protocol 2 client raised an unknown-action
  exception. The four combinations of dense or sparse IDs and direct
  or batched clients failed through each of three paths (dispatcher,
  response object and client exception). All twelve now work. The native
  `total` path made zero count calls throughout. Twenty negative cases
  check errors before dispatch or after an acknowledgement. Missing or
  invalid counts, short pages and unrelated errors cannot verify a write.
* `--mix-scope` passed 1/52 on #44, 7/52 on 205b68f and 52/52 on
  5f09936. The initial 42 cases passed 1, 4 and 42 respectively.
  The expanded set adds persistent read failures after a lost reply and
  explicit refusals for four mixer actions. Twenty-eight cases use the
  real planner at −20 and 0 dB. Twenty-four drive its callbacks directly.
  A rejected probe cannot authorize a recovery write. A timeout after
  dispatch can. The server undoes faders, pans, EQ bands, stereo changes
  and the guarded ceiling relative to the selected snapshot. It compares
  the entire result with the checkpoint and reports manual differences.
  An explicit user restore still covers the full saved scope. A concurrent
  edit to the very control we sent remains indistinguishable from our own.
  The new list grows by one entry per attempted action within a bounded
  run. Recovery reads the mixer, checks the affected limiter separately
  when necessary, then verifies every saved value even for an empty plan.
  A bridge update enables precise pre-setter refusals. The older bridge
  cannot distinguish them from ambiguous failures.
  Three `--limiter` cases had simulated a tool edit by changing the fixture
  behind the tool's back. They now dispatch that change via the apply
  callback and assert the dispatch too. The original restore assertions
  and counts of 13/27 on #44 and 27/27 on 205b68f and 5f09936 still hold.
  The new group also tests preserving a genuinely external ceiling edit.
* `--best-scope` passed 2/16 on #44, 4/16 on 8d08fcc and 16/16 on
  a7c8185. On 8d08fcc a cutoff-only probe after a better audition led
  to resetting resonance as well. A manual change to 0.91 was lost.
  Acceptance now resets the set of knobs eligible for automatic recovery.
  The original backup remains available. The checks include unreadable
  resonance, an interrupted audition, denied and uncertain writes and
  proposals that really did move both controls. FL 26.2.3 with 3x Osc
  and scripted scores accepted 12 writes, probed one and reset just one
  (`--synth 4`). A separate edit of parameter 1 to 1.0 survived. The
  reported discrepancy and the explicit restore of all 114 controls were
  verified against actual FL readings.
* `--eq-refusal` passed 4/14 on #44 and 8d08fcc and 14/14 on 036f8f4.
  The first fixture used persistent count errors and passed 6/14 on each
  old revision because those errors also prevented an accidental reset.
  Making the errors transient before the fix exposed both extra writes.
  The bridge distinguishes preflight refusals from a failed probe, an
  exception after moving a knob and a lost reply. Full mix requests the
  distinction without adding a round trip. A refreshed bridge is required.
  The FL getter failures are simulated against the actual handlers.
  On the disposable FL 26.2.3 project, `--mix` submitted an invalid
  frequency with a valid gain. FL reported the refusal and the next
  callback showed the same frequency, gain and width. A separate
  `--builtin-eq` run on 036f8f4 passed all 120 writes (maximum
  frequency error 0.341796875 Hz).
* `--unrelated-fx` passed 2/14 on #44, 8/14 on dbc124b and 14/14
  on fbf1ef9. The original implementation could miss a bad initial
  reading. Tightening all reads caused a regression during rollback.
  When an unrelated effect became unreadable after a trim, Master
  stayed at −4 dB and the limiter at 0.6999500393867493 instead of 0.85.
  The updated bridge reads just the dispatched controls for recovery,
  then verifies everything. Six persistent FX failures still produce a
  verification error while both controls return to their saved values.
  Three extra tests exercise a missing, unreadable or replaced limiter,
  leaving it untouched and restoring the fader.
* `--track-refusal` passed 12/15 on #44 and dbc124b and 15/15 on
  9a08156. A transient track-count drop during range validation caused
  recovery to perform the only write and erase a manual change to 0.9.
  A refreshed bridge tells the optimizer when it never entered a fader,
  pan or stereo setter. A partial write or failed readback remains in
  scope. Both groups use the real file client and dispatcher with
  simulated FL APIs. These checks do not estimate fault prevalence.

* `--tx-history` passed 10/16 on #44, 6/16 on 4c12c28 and 16/16 on
  a1aec8e. In review, preparing a rejected commit advanced a pending
  manifest from v0002 to v0003 even though the FLP was unchanged.
  Confirmation now validates the synchronized project, samples and patches
  before reading history, projects recovery in memory, then checks permissions
  again after approval. Rejection, a declined prompt and newly restricted
  paths leave both files byte-identical. An accepted edit inherits v0003.
  Each case ran with an existing and a rehydrated manager. Two additional
  peer-append checks also run in `--followup`.

On FL 26.2.3, run the following before loading instruments or making any
edits in the disposable project. Set `$scratch` to the folder containing
that copy of the Basic template and verify the PID as described above.

```powershell
.venv/Scripts/python.exe scripts/check_session_live.py --scratch-pid $owned.Id --tx "$scratch/PassTwoBench.flp"
```

The MCP test on 6267d1e injected a failed final manifest save and simulated
confirmation decisions on a second private copy. Refusal and decline preserved
both files. Approval recovered v0002, changed 131 to 142 BPM and rollback
restored the exact prior bytes. The real FL changed flag stayed clear.

On FL 26.2.3 with 9a08156, `--mix` obtained three explicit refusals on
track 999. It then moved the actual Master fader and limiter ceiling,
insert pan, stereo separation and an EQ band. The driver injected a
failure into replies for full checkpoint reads during rollback.
The tool reported failed verification. After lifting the injection,
the independent two-track diff was empty and the exact ceiling matched.
The offline cases above inject at individual FL getters instead.

On the disposable FL 26.2.3 project, `--mix` set Fruity Limiter Gain to
0.375 outside the planner, injected one unreadable Gain result and checked
the actual post-recovery snapshot. Both with and without a prior −4 dB
trim, the only difference left was Gain and the tool reported it. The
bridge also refused a mismatched effect name before the first probe.
The successful ceiling round trip and simulated residual still passed.

On the disposable FL 26.2.3 project the `--synth 4` check translated
parameter addresses on the client and ran four adapter variants at
611f223, five at 66522e3 and six at aba5410. Each
changed a real EQ 2 frequency, detected the difference and restored
the mixer. Losing the first variation reply reset exactly eight 3x Osc
controls in each case. Independent native reads matched all 114 values
before cleanup. The direct-only client also mapped and saved the synth.
The fifth adapter used an inline count, no separate count method, a
trailing space on the FX slot name and an intentionally stale setter
display. The verified response matched the native EQ 2 read of `3557Hz`.
The sixth adapter consumed each real count response and substituted
the dispatcher's unknown-action failure before the protocol client
decoded it. The same EQ 2 readback and recovery checks passed. The
bundled bridge supplies `total` and does not need this extra call.
Hiding each slot in turn on the first scan with widths on and off
stopped all four single and four iterative fits and kept Band 7 at +6 dB. These were injected
reply faults. We did not provoke a real FL API failure.

The `--mix` check on 611f223 also kept the native Fruity Limiter
readings, translated their IDs on the client and appended simulated
rows through position 512. The independently reported total was 513.
It found the same physical ceiling and verified the translated final ID
1512. The subsequent native 0 to −1 dB edit and rollback passed without
that translation. The large inventory itself was simulated.

The `--synth 4` live check injected failures on 3x Osc in FL 26.2.3.
A simulated command-file denial published zero setters. Withholding a real
acknowledgement after FL executed 12 edits led to 12 resets. Returning −1
on an untouched knob after a variation triggered eight resets for eight
edits. Keeping the fault through verification produced an explicit failure.
An independent snapshot matched all 114 controls before manual cleanup in
all four runs. These are controlled faults on real controls.

In four further 3x Osc trials the harness supplied a stale expected label
and FL itself refused the affected writes. Design rejected 12/12 or 1/12
and reset 0 or 11 controls respectively. Variations rejected 8/8 or 1/8
and reset 0 or 7. The two partial cases returned all 114 labels and only
the 11 or 7 requested values in the recovery scan. All four independent
snapshots matched 114/114 before cleanup. Throwing FL getters were simulated
offline. The live trial exercises the corresponding selective read.

The three `--layout` count checks stop at the first audition. Each cell
shows exchanges / rows read on a cold map, then the two warm observations.
These are deterministic fixture counts. The longer scan for the 2,049-control
plugin includes labels that #44 never checked. There is no timing claim.

|Controls|#44|37ddc74|bcd628e|
|---:|---|---|---|
|2|7/4, 5/3, 5/3|3/4, 3/4, 3/4|1/2, 1/2, 1/2|
|114|7/228, 5/115, 5/115|3/228, 3/228, 3/228|1/114, 1/114, 1/114|
|2,049|29/3072, 20/2049, 20/2049|34/4097, 34/4097, 34/4097|17/2049, 17/2049, 17/2049|

* In three real wake-only trials per version, resolving the channel after idle
  succeeded 0 → 3 times and numeric lookup succeeded 3 → 3. A subsequent lookup
  of the default insert also improved 0 → 3. Only the channel is the first idle
  call. This reproduces a freshness check and a filtered-name issue, not every
  reported timeout. No p95 or p99 claim follows from three repetitions.
* A real scratch session exercised checkpoint, mute, diff, restore, patch,
  control map, a failed score replacement and the corrected single-note edit.
  A mismatched layout checksum blocked both restore and morph. Restoring
  the matching EQ 2 patch preserved all 36 values on live readback.
  A 3x Osc trial shaped a sound, generated two variations and restored all
  114 parameters. In an early trial isolated process capture returned silence. The real design
  call aborted with zero iterations and a verified unchanged patch. A separate
  run substituted a fixed feature vector for the unavailable audio feedback.
  Two iterations and rollback used actual FL controls. The 3f1e690 rerun
  also completed two iterations using real process capture. Neither trial
  establishes a listening preference. No driver, device or system volume changes were made.
  The check compares a committed FL readback because the host quantizes velocity.
  FL Studio 26.2.3 build 5893, API 46, 186 passed, zero failed, one inapplicable
  balance check without audible role measurements. With FL closed we temporarily
  deployed the updated bridge. Both wrong-name writes were refused and left
  the checkpoint unchanged. A valid equal-endpoint morph and restore each
  matched all 36 original EQ values exactly. After closing
  the disposable instance we restored and verified the original bridge and
  Piano Roll state byte-for-byte. No MIDI or client configuration was changed.
  Refresh the bridge with `fl_setup(action="update_bridge")` for strict slot
  reads, in-callback guards, probe recovery and the FL 26.2 built-in EQ fix. Older bridges
  ignore optional setter arguments.
  No live macOS or FL 2024/25 validation.


### What reaches an agent

The compact schema listing stayed at 25,120 B. The table counts only the response
texts for the indicated calls. Counts are medians of three alternating pairs unless
indicated. The default `fl_ping` includes the cached score. Requesting
`include_notes=False` was already possible in #44 and is **not** counted as a gain.

|Workload|o200k_base before → after|Serialized bytes before → after|Reproduce|
|---|---:|---:|---|
|Full ping with 511 cached notes|74,072 → 49,491 (−33.2%)|384,523 → 267,866 (−30.3%)|`Measure-Session agent --held --pairs 3`|
|92 prior searches|128,174 → 90,564 (−29.3%)|944,718 → 800,654 (−15.2%)|Same command|
|24 new development prompts, 13 pairs|38,554 → 27,646 (−28.3%)|280,619 → 238,198 (−15.1%)|`Measure-Session requests --previous ecfcaea --pairs 13`|
|50 new blind prompts|79,183 → 56,771 (−28.3%)|574,867 → 487,958 (−15.1%)|`Measure-Session requests --held --pairs 3`|
|Frozen agent decisions, 18 MCP calls|9,450 → 7,480 (−20.8%)|70,679 → 63,241 (−10.5%)|`Measure-Session trace --pairs 3`|

All search token quartiles equal the medians. The score had an after IQR of
49,490.5–49,492. Tokenization of the temporary path can vary. The MCP SDK still
delivers both representations. Only exact generated indented text of 512 to
2,000,000 characters is eligible. Errors, multi-block media, custom summaries and
structured content are unchanged. Extra serialization on matching calls costs CPU.
For example, the worker for the 92 queries and two pings used 1,547 → 1,828 ms
median CPU, with only three samples. Clients reading only structured data save
wire bytes and may see no model context savings.

**Discovery remains difficult.** An independent writer contributed 24 development
prompts. A separate writer sealed another 50 before implementation, with the
answer key kept out of the checkout until product freeze at `076ba60`. Both sides
got 5/21 first and 10/21 top three on development and **9/46 first and 18/46 top
three** on the blind set. Three development requests and four blind requests
require abstention and were excluded from ranking. Blind case 21 asks for 1.4
on a normalized 0–1 scale. None of the blind top threes changed. Returning candidates does
not imply it is safe to act. The two sets and the earlier 18-prompt probe have
different tasks and scoring. That old probe scored 8/18 on the current checkout.

Read the [independent agent trial](blind-results.md) for all decisions and misses.
On the frozen candidate one agent achieved 6/10 selected goals, including an
out-of-range clarification. Three tasks required a live bridge and one question
missed an ambiguity. Ten searches, eight action calls, one refined search, no
repeated actions. This is a qualitative trial with a selected sample. There was
no second independent agent trial on main. Replaying a fixed sequence can test
execution and context, but cannot estimate a change in agent success.
The independent evaluator checked the frozen decisions again after the fixes.
The 18-call in-process SDK comparison matched the structured results, error
text, blocked calls and unchanged inputs. Total tool count stayed at 18.
The response token counts and wire sizes were identical within each version
in all three pairs. This run overlapped offline checks. The elapsed medians
were 2,894 → 3,010 ms. There is no timing claim. It excludes model thought,
producer replies, transport framing and actual FL execution.

### Cost, risk and stopping points

* The bounded file reader keeps the size guard and reads a sentinel byte.
  An unexpected growth takes a bounded extra read loop. On the first project
  the parser allocation peak fell from 268,444,422 to 26,136 B and process
  peak from 358.6 to 116.5 MiB. The session still does independent reads for
  validation, backup, compilation and verification. Combining the diff read
  with parsing broke the existing patchable parser interface and was reverted.
* Fresh lookup works within a single call, including default insert names.
  It can cost a wake or a larger list. Ambiguity still fails. Ordered reads
  cover at most four 128-value pages per batch. Plugin identity and totals
  must agree across pages. Checkpoint and patch writes remain sequential.
  Four-track worker peak was 33.9 → 34.0 MiB and median CPU went from 78 to
  47 ms. Two-track CPU increased from 31 to 47 ms. Earlier runs varied in direction.
  No CPU or peak figures here cover FL.
  A multi-callback read is not atomic against manual edits. A final manual
  change after the backup can still race a write. No retry of uncertain edits.
* Only classifications are reused. The on-disk cache is capped at 128 entries
  on insertion. Even a warm hit reads all live labels and values together in
  pages of 128. The cache test counts one classification over two maps and
  exactly one read per row per map. Counting only multi-row page calls missed
  the unbounded search and single-row reads. Full snapshots now
  include unnamed and previously truncated parameters. Above 16,384 controls
  they fail explicitly. New patches store an ordered label digest. Restore
  and morph read up to 128 values per page to check it, even for previews.
  A mapped-only backup now also reads all pages. Legacy files without a digest
  retain their name check. Changes hidden behind identical names and labels
  cannot be detected. Callers must retry a stale plan and fix misspellings
  that used to be silently dropped. Controller assignment errors can require
  a manual MIDI selection even when script installation succeeded.
  In live design, failed snapshot persistence now blocks the edit. Rechecking
  after audition and before rollback costs additional reads, especially for
  large plugins. If the target changes, restore the original plugin layout
  before using the saved backup. The tool will not write a stale rollback.
* Preview still decodes the complete written file and measures true peak and
  loudness. Full analysis keeps its original fields. Waveform, meter, padding,
  channel count, finite-sample and delay checks are in
  [test_preview_equivalence.py](../tests/test_preview_equivalence.py).
  The full-file hashes include the headers. No artistic change is intended or
  claimed. Reusing an old file's loudness, reducing the oversampling factor,
  changing the oscillator or skipping the final decode would risk wrong results.
  No new dependency, background thread, bridge protocol or extension default.

### Unsuccessful experiments and remaining opportunities

1. **Discovery and safe recovery.** Roughly three fifths of the eligible blind
   prompts still had no acceptable choice in the first three. More weight for
   rare title and identifier terms gained FPC but lost rollback on development,
   still 5/21. The rejected experiment is in `scripts/check_long_queries.py`.
   No prompt-specific routing, learned service or new model. A future general
   approach needs new sealed cases, abstentions and actual execution trials.
2. **Cold connection.** Stdio through listing was 1,798 → 2,155 ms and first
   search 285 → 280 ms. Together 2,406 [1,375–3,099] → 2,606 [1,136–4,561],
   only 7/13 wins. SDK imports, file opens, compilation and schema registration
   remain substantial. Deferring registration to the first real call would
   leave this user waiting. The in-process group browse saving does not imply
   a faster cold connection. Adding a keyword before that edit took 472 → 386
   ms, only 9/13 wins. The full development search took 857 → 620 ms, 11/13
   wins with overlapping IQRs. No accepted speedup for either path. Trying to
   compact the high-level SDK result first was a no-op. The middleware sees
   a serialized dictionary.
3. **Audio and iteration.** Standalone loudness was 1,164 → 1,021 ms with
   overlapping quartiles and 4/7 wins. The EQ plan took 458 → 410 ms and
   critique 1,000 → 1,065 ms. No speed claim. The first preview meter prototype
   shadowed a flag with a frame count. A short-file check caught it. The table
   uses the corrected runs. A general cross-call cache for uploaded takes,
   plugin values or entire renders would have to survive external file edits,
   state changes and restarts. The measured savings here need no such cache.
4. **FL responsiveness.** The reproduced name lookup failure now has a specific
   fix. The separate sporadic timeout still lacks a repeatable cause. A missed
   wake, a modal prompt and a busy load need different handling. Increasing all
   deadlines, assuming availability, retrying writes or removing the second
   readback can turn a delay into an incorrect edit. Future field traces should
   distinguish these events before tuning timeouts.
5. **Setup and developer checks.** Failures now name the incomplete step.
   First-run latency was small relative to discovery and rendering. Leave the
   user's environment and the existing timing budgets intact.


### Replication, review and provenance

The [archive](../benchmarks/session-results.json) preserves the observations
by pair index. Each version had a fresh worker per observation, with the same
driver and dependencies, project fixtures and thread settings. Order alternated
AB/BA or ABC/CBA. The OS, disk cache and other projects were left alone. There
was no controlled cold boot. Use `--previous` to include the middle version.
The older raw series predate immutable ref storage. These are the corresponding
source revisions for replay with `--head` in place of HEAD in the helper.

|Series in archive|Source or closest committed version|
|---|---|
|`guard`, `idle`, `edit-held`, `checkpoint*`, `patch`, `patch-held`, `analysis-r2`|Working tree trials during 9fc3002, 3cfadae, 426ee43, f2382ca, f3090c8, f3090c8, 59b1e47 respectively. These labels are approximate, not immutable source IDs.|
|`sketch-final`, `sketch-house`|Temporary tree 03af99d9, same src as 59b1e47|
|`revisions-final`, `preview-final`, `preview-default`|Temporary tree faab8ee3, then 5765321 restored the 4 kHz input floor on the loop path and used an equivalent slice conversion. Use the reruns below for the final code.|
|`agent-final`, `requests-text`|Tree e978bc9c, same src as ecfcaea|
|`agent-fast`, `catalog-fast`, `catalog-13`, `requests-13`, `startup-13`|Tree 719ae603, same src as add8561|
|`revisions-house`|5765321, the **roller** fixture despite the file label|
|`revisions-audit-final`, `sketch-audit-final`|33608c5, final audio code and stronger driver checks|
|`patch-recheck`, `patch-limiter`, `trace-final`, `requests-finalblind`|70ef2c7 after review fixes|
|`patch-guarded`, `patch-guarded-limiter`|64fb7f8, with 3a85511 as the middle version|
|`patch-final-eq`, `patch-final-limiter`|2edf74e, with 64fb7f8 as the middle version|
|`sketch-fallback-13`|8c1fd97, dry run and production build without stock presets|
|`eq-map`, `osc-map`, `*-identity`|265b983, with 8c1fd97 as the middle version|
|`cp-strict*`, `roundtrip`, `osc-coverage`|77d2a64, middle version 6af2de7. All three servers use the same updated bridge on one disposable project after the direct checks.|
|`cp-sentinel*`, `eq-receipt`, `osc-receipt`|40254b2, middle version 18d2c03. Same protocol with a fresh project and the 01eaffd bridge for all three servers.|
|`eq-display`, `osc-display`|0702aa0, middle version f2b4ca0. All three use the updated 0702aa0 bridge.|
|Series containing `-readback`|835c70c, middle version ecef5bc. All three use the updated 835c70c bridge.|
|Series ending in `-progress`|4003e8a, middle version d4c0266. Three triples per patch and map fixture for output and exchange checks only, on the same 835c70c bridge.|
|Series ending in `-normalized`|2ea9fdd, middle version 22e7d32. One disposable project and the same 8be38a8 bridge across all three server versions.|
|Series ending in `-exact19`|b944029, middle version 5ab853e. Shared 4d10280 bridge. The 3x Osc fixture reset uses the 37f71c0 driver. Older patch runs used the five-place comparison in the original drivers.|
|Series ending in `-adapters`|32f9fa8 with 2ec9f5b in the middle. One FL 26.2.3 scratch project and the same bridge across the three servers. These measurements use native IDs.|
|Series ending in `-addresses`, including both checkpoints|4c5e12e with 231ee69 in the middle, native IDs on the same FL 26.2.3 project and 4c5e12e bridge for all three servers.|
|Series ending in `-formats`|611f223 with 2e62a72 in the middle. One FL 26.2.3 scratch project and the same 611f223 bridge across the three servers. Native IDs and inline totals.|
|Series ending in `-contracts`|66522e3 with 0d75b85 in the middle. Native IDs and inline totals on one disposable FL 26.2.3 session with the same bridge across the three servers.|
|Series ending in `-rpc-count`|aba5410 with ea8c09a in the middle. Native IDs and inline totals on one disposable FL 26.2.3 session with the same bridge across the three servers.|

An initial independent review of the entire product diff at 076ba60 **blocked**
on seven findings. The reviewer also reproduced the saved edit improvement in
seven pairs. Their rounded edit times in ms were 1739/286, 1631/341, 1955/581,
2017/689, 1216/343, 5571/301, 2033/459. The primary evidence remains the raw
archive above. Fixes address two stale layout paths, incomplete snapshots, mixed
assignment results, mutable ref labels, orphaned previews and the export digest.
The driver now pins Git object IDs before extracting code and refuses to extend
a working tree comparison. Worker temporary directories own the previews and
are removed on success and failure. See `tests/test_session_measurements.py`.

A second completed independent review at 3a85511 confirmed all seven fixes
and blocked on four new issues. It reproduced a same-name layout switch on
restore and morph, a variation plan reused across a baseline change, stale
design and rollback controls across audition, and a leaked preview on a
failed backup. Its separate edit run took 722 → 176 ms in seven pairs.
64fb7f8 added the ordered layout guard and bound variation plans to their
backup. 2edf74e checks iteration targets, uses saved baseline values for
rollback and confines cleanup to the requested audition destination.

A third review at 8c1fd97 reproduced the saved edit improvement and the
35-case replay. It blocked on unbounded warm reads, blank plugin identity
and failed test collection in the source distribution. The new bounds
checks above reproduce both plugin issues. A Hatchling source archive
at 5577268 had one collection error importing measurement helpers. After
including both modules at 70d1735, the unpacked archive collected all
4,424 tests and its four measurement tests passed. Wheel contents and
runtime dependencies are unchanged. To repeat from a checkout at either
revision (Python 3.12 and uv, no FL required):

```powershell
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$dir = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()))
uv build --sdist --python $python --out-dir $dir.FullName
& $python -m tarfile -e (Get-ChildItem $dir.FullName -Filter '*.tar.gz').FullName $dir.FullName
Push-Location (Get-ChildItem $dir.FullName -Directory).FullName
try {
    & $python -m pytest --collect-only
    & $python -m pytest tests/test_session_measurements.py
} finally { Pop-Location }
```

A fourth review at 6af2de7 independently timed the saved edit at 825 → 238 ms
in seven pairs. It blocked on the three issues reproduced by `--slots` and
`--writes` above. 3547883 made checkpoint reads strict. 77d2a64 added
between-batch and in-callback checks and verifies successful final auditions.

A fifth review at 18d2c03 reproduced the edit at 1,021 → 231 ms in seven
pairs. It blocked on the unlinked control value, orphaned recordings and
misleading partial write counts. Commits 01eaffd, b85a89c and 40254b2 address
these findings. A separate evaluator verified the seal, rescored the original
agent trial and independently reproduced the 50 searches and 18-call replay
on 18d2c03. This adds verification, not new blind subjects.

A sixth full review at f2b4ca0 confirmed all 96 earlier regression cases,
467 selected tests and matching outputs on 60 additional audio fixtures.
Its seven-pair medians were 758 → 201 ms for editing and 2,742 → 2,259 ms
for sketching. It blocked on the post-set display exception fixed by
0702aa0. A separate evaluator confirmed both blind digests and all 18 calls
against the original freeze and reproduced the published context results
against #44. Twelve eligible prompts shared target tools with development
cases. The wording was unseen. The executable replay checks abstention,
while the recorded clarification wording requires manual evaluation.

A seventh full review at ecef5bc confirmed all 105 earlier regression cases,
452 selected tests, 45 extra exact audio comparisons and 74 identical
structured search responses. It reproduced the saved edit at 801 → 194 ms
(7/7), but **did not reproduce** the sketch speedup. In 13 pairs including
the initial seven, 3,123 → 2,802 ms (−10.3%, 10/13) had overlapping IQRs.
The output digests matched. Treat sketch speed as load-sensitive. These are
independent reviewer observations, separate from the archived series. The
review blocked on the failed second restore fixed in 835c70c. An independent
evaluator also confirmed the sealed requests, all 300 suggestions in order,
18 calls and the original 6/10 outcomes at ecef5bc.
The first full local run on 835c70c had one failure in an existing test.
A failed rollback surfaced a runtime error as a validation error. d09d7e5
preserves the distinction. The expanded replay includes the original
mid-apply test and checks the exception type on both new double failures.

An eighth complete review at d4c0266 reproduced editing at 689 → 180 ms and
sketching at 2,758 → 2,264 ms (both 7/7), with matching outputs. It verified
the first 118 checks, 509 selected tests, 48 loudness reports, 80 additional
DSP comparisons, the stronger roller export digest and identical schemas
for 15 compact, 65 lean and 292 full tools. It blocked on misleading
post-edit advice, reliance on display text and missing attachment warnings.
The fixes in f5db9b6 and 4003e8a preserve patch and control-map digests and
exchange counts in all twelve live triples vs d4c0266. A separate evaluator
confirmed all 300 suggestions, the 18-call replay and 6/10 trial outcomes
at d4c0266.

A ninth review at 37ed74a independently checked all 16 archived primary
comparisons, 142 safety checks, 599 selected tests and 116 extra audio
comparisons. It reproduced editing at 639 [638–655] → 162 [159–187] ms
and the house sketch at 2,883 [2,798–2,995] → 2,210 [2,130–2,251] ms
(7/7 both). Creation alone missed at −13.7%. It blocked on the EQ step
limit, unverified semantic writes and locked files and found a preexisting
warning gap at note-off. The three new modes above cover these cases.
An independent evaluator matched all 300 search suggestions, response
sizes, tokens, errors and ten original decisions across three triples
per scenario against #44 and the first implementation freeze.

The tenth review at cf6d47f checked all 80 files, 185 regressions, 869
selected tests, 36 loudness reports and 50 DSP buffers. Editing took 642 →
160 ms in seven pairs with matching checksums and byte-exact rollback.
It blocked on stale real-unit writes, failed probe recovery and the
closed-loop precision issue covered above. A separate evaluator repeated
the blind comparison against #44 and the freeze. Reversing the submission
order preserved every suggestion. All original decisions, response sizes,
tokens and errors matched. Input bytes and modification times stayed fixed.

The eleventh independent review at 22e7d32 found the normalized parameter
issues above. All 16 archived timing claims passed recalculation. The
reviewer reproduced the saved-project edit at 638 → 157 ms and the second
sketch at 2,534 → 1,820 ms, both 7/7 with matching digests. The 215 prior
regressions, 1,159 selected tests and 480 independent audio comparisons
passed. Another evaluator confirmed all 300 suggestions and all 18 calls
against the initial freeze and #44, down to byte and token counts.

The twelfth reviewer covered all 80 files at 37ddc74 and found the
first-audition layout issue. Editing took 640 → 170 ms in seven pairs,
with seven wins and identical output. All 16 archived timing claims
passed recalculation. The reviewer also passed 1,195 tests and 249 prior
regressions, with 45 matching full reports and 90 matching previews.
A separate evaluator checked all ten original decisions and arguments,
all 18 calls and four unchanged input files including modification times.
Reversing the prompt order preserved all 300 ranked suggestions.

The thirteenth reviewer checked all 81 files at 1d4a237, confirmed the
layout fix with 16 further changes and eight valid cases and found the
limiter and Pitcher failures described above. All 16 archived timing
claims recalculated correctly, 280 targeted checks and 897 selected
tests passed, and 36 more audio reports matched. The independent blind
replay reproduced the 18 calls and all ten decisions. Original, reversed
and shuffled orders kept all 300 ranked suggestions.

The fourteenth reviewer checked all 84 files at 5ab853e. They reproduced
editing at 838 → 191 ms (7/7) and confirmed 1,312 selected tests, all 355
prior checks, 45 matching audio reports and 90 DSP comparisons. They found
the morph precision error and an import failure with the console pytest
launcher on the unpacked source distribution. A separate evaluator repeated
the blind replay, confirmed the 300 suggestions and verified the input files.

The fifteenth reviewer covered all 86 files at 2ca3f1a. They confirmed
the 16 timing gates, both test launchers, 1,074 selected tests, 380 targeted
assertions and matching outputs in 100 audio and 198 DSP comparisons.
They reproduced the saved edit at 717 → 169 ms, the sketch at 2,731 →
2,308 ms and the catalog through edit at 293 → 176 ms (seven wins each).
Their automatic rollback finding prompted 3f1e690. An independent evaluator
also replayed the sealed cases on 2ca3f1a with unchanged choices and ranks.

The sixteenth reviewer checked all 87 files at 77b125f. They confirmed the
16 timing gates, both test launchers, 398 regressions, 1,343 selected tests,
132 matching DSP outputs and 45 full meter reports. The linked knob and
Master ceiling examples above came from that review. The independent
sealed evaluation on 77b125f confirmed all 18 calls and all 300 ranked
suggestions in three submission orders, with unchanged input timestamps.
These independent timing repeats are separate from the archived series.

|Task|#44 median [Q1–Q3] ms|77b125f median [Q1–Q3] ms|Wins|Gate|
|---|---:|---:|---:|---|
|Saved project|679 [656–732]|182 [176–201]|7/7|Pass|
|Sketch|2,502 [2,416–2,652]|2,192 [2,090–2,210]|13/13|Miss, 12.4%|
|Jam revisions|4,648 [4,492–4,749]|3,385 [3,295–3,396]|7/7|Pass|
|Held preview|1,771 [1,746–1,840]|1,354 [1,245–1,387]|7/7|Pass|
|Catalog|275 [261–288]|152 [142–175]|7/7|Pass|
|Held critique|767 [753–806]|832 [792–907]|1/7|Miss, overlapping quartiles|

The seventeenth reviewer checked the complete diff at 6433d8e. They
reproduced the two new failures covered by `--dispatch` and `--master-layout`.
All 205 earlier cases they ran passed, along with 1,090 selected tests,
80 independent complete loudness comparisons and 256 DSP comparisons.
The independent sealed evaluation confirmed all ten choices, the 18-call
replay, all 300 suggestions in three submission orders and byte-identical
compact, lean and full catalogs. The evaluator found no change to the four
inputs or their timestamps. Neither review established improved agent success.

The 16 archived headline rows met the original rule when recalculated.
These separate repetitions on 6433d8e include both successes and misses.
Use `.venv/Scripts/python.exe scripts/measure_workflows.py CASE --base $base --head 6433d8e --pairs 7`
with the setup above. Append `--held` where marked H. The last three
metrics come from one `analysis --held` run. For sketch keep
`--json first-seven.json` and rerun with `--pairs 13 --extend first-seven.json`.
Times in ms exclude tokenization. Search timing here covers the deterministic
verbatim request set only. The 18-call trace had no accepted speed gain.

|Task|#44 median [Q1–Q3]|6433d8e median [Q1–Q3]|Wins|Gate|
|---|---:|---:|---:|---|
|edit|731 [713–755]|197 [191–199]|7/7|Pass|
|preview H|1,979 [1,920–1,994]|1,431 [1,420–1,476]|7/7|Pass|
|revisions H|4,692 [4,622–4,795]|3,385 [3,167–3,496]|7/7|Pass|
|sketch|2,700 [2,622–2,833]|2,296 [2,289–2,366]|7/7|Miss|
|sketch extended|2,665 [2,524–2,810]|2,270 [2,157–2,296]|13/13|Miss, 14.83%|
|catalog|246 [237–262]|149 [137–152]|7/7|Pass|
|catalog H|286 [270–305]|265 [264–288]|5/7|Miss|
|requests H|728 [710–732]|551 [532–565]|7/7|Pass|
|trace|2,302 [2,287–2,322]|2,274 [2,222–2,346]|4/7|Miss|
|critique H|881 [862–914]|846 [840–859]|7/7|Miss|
|loudness H|902 [891–920]|883 [856–898]|6/7|Miss|
|plan H|374 [369–377]|352 [346–358]|6/7|Miss|

Rounded observations in pair order, #44 / 6433d8e. Jam uses `revisions`.

```text
edit       764/193 731/199 708/199 714/181 746/205 786/197 712/189
preview H  1955/1411 2036/1429 1987/1493 1847/1431 1885/1488 1979/1394 2002/1465
Jam H      5007/3596 4562/3385 4139/3006 4692/3035 4772/3716 4818/3298 4682/3395
sketch     2810/2290 2946/2288 2700/2296 2524/2157 2554/2372 2855/2392 2689/2360
extension  2454/2064 2394/2026 2665/2012 2817/2223 2642/2170 2367/2270
catalog    278/167 270/152 240/149 234/134 246/136 234/153 255/138
catalog H  286/286 240/302 312/264 271/289 368/260 269/265 299/265
requests H 734/592 704/561 728/527 682/537 760/523 716/570 729/551
trace      2984/3326 2317/2354 2327/2241 2283/2337 2281/2204 2291/2079 2302/2274
critique H 922/838 880/852 881/865 905/846 844/842 830/809 1121/867
loudness H 900/884 928/859 912/883 902/912 882/833 883/854 963/945
plan H     373/346 380/352 365/345 374/335 380/382 375/353 364/362
```

The eighteenth reviewer covered all 87 files at b3cc64a. They confirmed
61/459 → 459/459 on the earlier cases and found both gaps addressed by
`--publication` and `--variation-reset`. They passed 878 selected offline
tests and 465 additional audio and meter comparisons. The reviewer
confirmed the byte counts without a tokenizer. The independent sealed
evaluation separately reproduced the token counts, byte-identical tool
catalogs and 300 suggestions in three orders. No ranking improvement.
On the 34 eligible prompts sharing no target with development, first
place scored 7/34 and top three 15/34. The four abstention prompts still
returned suggestions, including a destructive action in case 4.

The following independent repetitions use the same commands as above
with `--head b3cc64a`. Only `requests` takes `--held` here. Extend the
first seven pairs for `trace` to 13, preserving the original observations.
All task digests matched. Catalog readiness alone rose 2.46% (2/7 wins)
and sketch creation alone saved 13.34% (7/7), both below the gate.
The trace worker peak was 414.0 → 170.9 MiB. Search on these fixed
prompts includes no model decision time.

|Task|#44 median [Q1–Q3] ms|b3cc64a median [Q1–Q3] ms|Wins|Gate|
|---|---:|---:|---:|---|
|edit|718 [686–753]|189 [171–208]|7/7|Pass|
|sketch|2,683 [2,550–2,751]|2,140 [2,126–2,224]|7/7|Pass|
|revisions|4,299 [4,185–4,364]|3,098 [3,077–3,208]|7/7|Pass|
|catalog|263 [254–300]|180 [155–189]|7/7|Pass|
|requests H|640 [591–689]|457 [442–513]|7/7|Pass|
|trace extended|2,225 [2,176–2,407]|2,174 [2,106–2,495]|7/13|Miss|

Rounded observations in pair order, #44 / b3cc64a.

```text
edit       718/214 766/179 777/202 665/164 642/157 707/189 740/220
sketch     2683/2028 2463/2116 2336/2140 2730/2248 2799/2199 2772/2310 2636/2136
revisions  4342/3205 4128/3480 4156/3098 4213/3211 4620/3031 4386/3063 4299/3092
catalog    260/182 366/197 321/170 263/140 234/180 248/135 279/228
requests H 640/512 711/515 538/440 666/434 733/457 639/575 543/444
trace      2854/2572 2176/2052 2225/1912 2207/2106 2206/1965 2016/2132 2029/2174
extension  2598/2615 2001/2151 2407/2495 2386/2590 2399/2299 2472/2268
```

The nineteenth reviewer examined 88 files at 1430680 and confirmed
70/512 → 512/512. They found two more recovery failures reproduced in
`--callback` and `--getters`. They passed 768 selected tests and verified
36 additional full meter reports and six DSP paths. Tool annotations and
schemas matched for all presets. No prompt text showed up in runtime code.
A separate replay reproduced all 18 calls and all 300 suggestions. The
original choices and fixture bytes, timestamps and identities matched.

Use the commands above with `--head 1430680`, seven pairs for edit,
revisions and catalog, 13 for sketch and requests. Only requests uses
`--held`. The two longer runs include the first seven pairs. All workflow
output digests matched. Rows within a workflow overlap.

|Task|#44 median [Q1–Q3] ms|1430680 median [Q1–Q3] ms|Wins|Gate|
|---|---:|---:|---:|---|
|edit|696 [661–729]|172 [161–221]|7/7|Pass|
|sketch|2,730 [2,551–2,850]|2,287 [2,132–2,330]|13/13|Pass|
|first WAV|1,611 [1,553–1,732]|1,437 [1,330–1,481]|13/13|Miss|
|warm 22.05 kHz|313 [296–344]|244 [219–258]|13/13|Pass|
|warm 44.1 kHz|732 [692–845]|603 [558–626]|12/13|Pass|
|revisions|4,808 [4,689–4,912]|3,424 [3,162–3,480]|7/7|Pass|
|catalog|249 [234–299]|149 [140–164]|7/7|Pass|
|ready|83 [77–102]|80 [78–87]|6/7|Miss|
|requests H|643 [573–676]|472 [453–530]|12/13|Pass|

Rounded observations in pair order, #44 / 1430680.

```text
edit       653/298 785/204 668/160 651/163 701/157 757/172 696/237
sketch     2566/2410 2718/2310 2963/2463 2850/2287 2796/2313 2971/2330 3191/2428
           2477/2130 2476/2132 2449/2234 2551/2031 2730/2158 2769/2001
first WAV  1598/1437 1611/1481 1732/1506 1728/1466 1720/1481 1768/1446 1813/1534
           1472/1338 1494/1302 1453/1436 1588/1264 1553/1330 1786/1270
22.05 kHz  292/282 304/226 386/274 351/244 344/245 333/254 398/268
           296/234 289/217 298/258 287/215 326/212 313/219
44.1 kHz   676/691 803/603 845/683 772/577 732/587 870/630 980/626
           708/558 692/613 698/539 675/552 850/615 669/512
revisions  4808/3499 4976/3424 4870/3996 4954/3460 4772/3181 4605/2978 4366/3142
catalog    311/174 288/156 249/149 237/140 232/134 347/139 230/172
ready      111/107 92/80 83/79 77/76 77/76 112/80 77/93
requests   564/791 801/629 727/442 643/530 573/498 611/456 742/452
           564/459 676/472 602/579 546/450 661/485 648/453
```

The twentieth review examined all 88 files at 2ec9f5b. The reviewer
confirmed 72/563 → 563/563, 54 complete meter reports, 192 DSP outputs,
the catalog sizes and all 16 archived headline timing decisions. The
review found two adapter regressions and reproduced a pre-existing
unbounded EQ edit. See `--sparse` and `--eq-read`. The table retains
this separate reviewer's sample, including two timing misses. Repeat with
`--head 2ec9f5b`, seven pairs for edit, sketch and revisions, 13 for
catalog and requests with `--held` on requests. The first WAV and warm
calls are phases of sketch. We recomputed this table from the rounded
observations below. The reviewer reported 393 ms for the 22.05 kHz
baseline and 8/13 wins for catalog readiness. The recorded values give
392 ms and seven strict wins with two ties. Neither decision changes.

|Task|#44 median [Q1–Q3] ms|2ec9f5b median [Q1–Q3] ms|Wins|Gate|
|---|---:|---:|---:|---|
|edit|837 [813–894.5]|208 [198.5–219.5]|7/7|Pass|
|sketch|3,107 [3,058–3,211.5]|2,566 [2,470.5–2,727]|7/7|Pass|
|first WAV|1,803 [1,775.5–1,920]|1,609 [1,573.5–1,698.5]|7/7|Miss|
|22.05 kHz|392 [379.5–408]|306 [268–319.5]|7/7|Pass|
|44.1 kHz|898 [894–912.5]|649 [626–689]|7/7|Pass|
|revisions|5,319 [5,127–5,520]|3,513 [3,495.5–3,864]|7/7|Pass|
|catalog|331 [323–371]|195 [175–220]|13/13|Pass|
|catalog ready|104 [97–117]|103 [94–107]|7/13|Miss|
|requests H|686 [653–760]|573 [526–599]|11/13|Pass|

Rounded observations in pair order, #44 / 2ec9f5b.

```text
edit       707/180 820/232 806/200 837/197 844/228 945/211 1152/208
sketch     2992/2651 3465/2890 3014/2566 3107/2424 3102/2477 3297/2803 3126/2464
first WAV  1759/1679 2010/1885 1731/1609 1803/1555 1792/1592 1979/1718 1861/1524
22.05 kHz  359/269 438/331 392/308 392/265 396/267 420/331 367/306
44.1 kHz   874/703 1017/675 890/649 912/604 913/617 898/753 898/635
revisions  5301/3674 5319/4054 5345/3508 4953/3513 4854/3465 5695/3483 5705/4951
catalog    371/266 392/220 361/191 345/212 400/227 331/195 314/191
           389/246 323/161 279/167 323/175 280/198 328/152
ready      117/149 114/112 119/104 114/103 124/107 101/101 104/104
           132/144 99/89 87/91 97/94 89/102 94/83
requests H 803/636 813/579 900/599 607/550 701/587 594/661 686/536
           705/526 653/573 673/518 613/510 760/481 663/690
```

At 231ee69 the next independent reviewer examined the full 88-file
diff and reproduced 80/621 → 621/621, all 16 archived headline timing
decisions and 118 additional passing tests. Both edited projects matched
byte-for-byte, as did rollback. All 27 additional meter reports and 24 DSP
buffers matched. The review found further issues with direct clients,
sparse recovery, mixer checkpoints and EQ slot discovery. See
`--adapters` and `--fit-slots` above.

This separate Windows replication used `--head 231ee69` and seven pairs
of `edit`, `sketch`, `revisions`, `preview --held` and `catalog`.
First WAV is part of sketch. The final three rows come from
`analysis --held --pairs 13`, retaining the first seven. Times in ms.

| Workflow | Base Q1 / median / Q3 | Head Q1 / median / Q3 | Median change | Wins |
|---|---|---|---:|---:|
| FLP edit and rollback | 653.6 / 675.4 / 709.2 | 163.5 / 171.8 / 188.8 | −74.57% | 7/7 |
| Complete sketch | 2867.0 / 2879.9 / 2903.3 | 2385.5 / 2409.4 / 2445.1 | −16.34% | 7/7 |
| First WAV only | 1744.2 / 1764.9 / 1782.1 | 1560.7 / 1575.9 / 1592.2 | −10.71% **miss** | 6/7 |
| Jam revisions | 4025.4 / 4162.7 / 4529.5 | 2913.5 / 2955.8 / 3254.1 | −28.99% | 7/7 |
| Held roller preview | 1629.6 / 1636.3 / 1647.7 | 1205.1 / 1226.1 / 1273.9 | −25.07% | 7/7 |
| Catalog through edit | 245.4 / 268.6 / 277.8 | 152.7 / 162.3 / 170.1 | −39.58% | 7/7 |
| Held loudness | 986.8 / 1019.1 / 1063.2 | 994.6 / 1018.6 / 1021.8 | −0.04% **miss** | 8/13 |
| Held EQ plan | 309.4 / 357.8 / 374.8 | 344.6 / 356.8 / 362.7 | −0.28% **miss** | 9/13 |
| Held critique | 744.9 / 834.6 / 857.3 | 785.2 / 836.3 / 842.5 | +0.21% **miss** | 6/13 |

Observations rounded to 0.1 ms in pair order, #44 / 231ee69.

```text
Edit
712.4/164.0 660.9/163.0 641.6/156.7 646.3/196.3
712.4/188.2 675.4/189.4 706.1/171.8

Sketch
2917.4/2655.6 2856.8/2458.8 2877.2/2359.5 2923.1/2371.3
2827.9/2399.8 2879.9/2409.4 2889.2/2431.4

First WAV
1819.5/1833.0 1754.3/1603.8 1778.0/1542.6 1786.1/1561.3
1712.5/1560.1 1764.9/1580.6 1734.0/1575.9

Jam revisions
4732.4/3517.7 4585.9/3740.7 4473.2/2990.4 4162.7/2955.8
4099.7/2892.4 3951.2/2889.1 3924.7/2934.6

Roller preview
1814.9/1402.4 1645.3/1226.1 1650.2/1199.7 1621.0/1201.8
1625.8/1257.9 1636.3/1290.0 1633.3/1208.5

Catalog
336.2/223.4 236.6/138.6 235.3/162.3 282.0/174.6
254.2/152.3 273.6/153.2 268.6/165.6

Loudness
1063.2/994.6 1024.9/1020.5 1075.7/1021.4 929.4/1002.0
1011.1/1021.8 1069.9/1030.3 1074.2/1038.4 1043.1/848.8
1019.1/851.8 1018.5/1013.0 986.8/1018.6 969.7/1059.9
866.0/874.2

EQ plan
380.0/356.8 378.2/344.6 357.8/351.1 313.9/363.0
373.4/362.6 380.5/362.8 356.0/362.3 374.8/302.9
309.4/302.2 369.0/362.7 305.6/356.8 301.0/391.9
304.7/303.5

Critique
880.5/859.2 851.8/785.2 820.2/836.3 740.0/835.0
857.3/844.0 890.0/842.5 834.6/855.4 840.9/751.7
733.8/735.1 759.5/840.5 744.9/840.1 726.6/836.3
861.5/738.2
```

At 2e62a72 an independent full review reproduced 104/697 → 697/697
and ran 156 more distinct tests. The reviewer found three regressions
in the adapter formats and the earlier iterative fitting problem described
above. Six presets and DnB matched in schema and order. The reviewer's
additional spot checks matched on 48 full loudness reports, 96 meter
subsets, 224 DSP buffers and a house transaction with rollback. Those
ad hoc probes supplement the committed checks.

The following Windows replication used Python 3.12 and single-threaded
BLAS. Times are inclusive Q1 / median / Q3 in milliseconds. Use these
commands with the baseline function at the top.

```powershell
Measure-Session edit --head 2e62a72
Measure-Session edit --head 2e62a72 --held
Measure-Session sketch --head 2e62a72 --pairs 13
Measure-Session sketch --head 2e62a72 --held
Measure-Session revisions --head 2e62a72
Measure-Session catalog --head 2e62a72 --pairs 13
Measure-Session catalog --head 2e62a72 --pairs 13 --held
Measure-Session requests --head 2e62a72 --held --pairs 13
```

| Workflow | Base | Head | Change | Wins | Gate |
|---|---:|---:|---:|---:|---|
| FLP edit | 627.1 / 629.5 / 633.3 | 152.1 / 153.8 / 157.0 | −75.6% | 7/7 | PASS |
| FLP edit, house | 710.2 / 727.9 / 773.4 | 176.8 / 180.3 / 191.9 | −75.2% | 7/7 | PASS |
| First trap WAV | 1340.6 / 1375.7 / 1397.6 | 1192.6 / 1227.7 / 1243.6 | −10.8% | 13/13 | MISS |
| Warm 22.05 kHz | 273.7 / 279.8 / 284.3 | 206.1 / 210.5 / 214.7 | −24.8% | 13/13 | PASS |
| Warm 44.1 kHz | 641.8 / 647.5 / 663.6 | 496.0 / 504.1 / 509.9 | −22.1% | 13/13 | PASS |
| Complete trap sketch | 2286.1 / 2307.6 / 2326.6 | 1898.9 / 1937.1 / 1957.9 | −16.1% | 13/13 | PASS |
| First house WAV | 1373.1 / 1457.1 / 1593.4 | 1176.0 / 1206.9 / 1251.1 | −17.2% | 7/7 | PASS |
| Complete house sketch | 2446.6 / 2607.0 / 2619.4 | 1834.8 / 1918.5 / 2004.3 | −26.4% | 7/7 | PASS |
| Jam revisions | 3931.4 / 3969.1 / 4006.5 | 2778.3 / 2883.7 / 2907.1 | −27.3% | 7/7 | PASS |
| Catalog ready | 71.2 / 71.6 / 74.4 | 70.1 / 71.9 / 75.5 | +0.4% | 7/13 | MISS |
| Catalog through edit | 215.9 / 219.3 / 221.2 | 125.8 / 129.3 / 131.6 | −41.0% | 13/13 | PASS |
| Catalog with keyword | 227.2 / 234.6 / 245.1 | 210.0 / 213.7 / 238.2 | −8.9% | 9/13 | MISS |
| 50 held-out requests | 565.0 / 592.4 / 605.0 | 458.0 / 468.0 / 482.1 | −21.0% | 13/13 | PASS |

All comparison outputs matched.

#### Raw observations for 2e62a72

Rounded milliseconds in pair order, base/head.

```text
edit       629/151 629/157 624/153 633/168 625/154 633/150 636/157
edit H     903/180 729/172 714/194 818/223 728/174 706/179 676/190
first WAV  1410/1244 1366/1246 1341/1190 1328/1183 1351/1193 1377/1241 1384/1208
           1376/1235 1398/1228 1300/1247 1302/1183 1444/1356 1421/1210
22.05 kHz  270/202 295/218 278/206 268/206 292/215 275/216 282/218
           284/208 280/211 274/212 266/206 284/210 299/211
44.1 kHz   638/510 639/495 641/496 742/510 644/492 674/542 642/505
           647/503 649/499 664/504 648/495 736/729 643/511
sketch     2319/1955 2299/1958 2260/1892 2338/1898 2286/1899 2327/1999 2308/1930
           2308/1947 2327/1937 2238/1962 2216/1884 2464/2294 2363/1932
first H    1457/1190 1383/1207 1364/1127 1597/1162 1340/1248 1590/1255 1983/1326
sketch H   2501/1824 2607/2123 2393/1845 2610/1800 2372/1918 2629/1950 3303/2058
revisions  4368/2925 3911/2909 3988/2884 3951/2905 4026/2790 3969/2749 3912/2766
ready      116/94 78/70 73/71 69/72 71/70 71/70 70/70
           72/76 74/70 73/76 71/73 71/76 76/73
catalog    282/157 221/126 220/127 215/127 219/129 217/125 216/126
           219/135 227/126 214/132 216/132 220/135 223/131
catalog H  244/276 234/214 268/210 232/208 245/230 222/212 227/271
           221/213 223/238 235/214 321/210 238/210 265/273
requests H 565/405 534/409 538/448 607/539 561/466 593/476 592/468
           609/482 690/522 583/458 576/520 605/459 597/469
```

The full review of 0d75b85 reproduced 120/796 → 796/796 in the
previous 37 groups and found three additional adapter regressions.
See `--adapter-contracts` above. The reviewer also ran 1,324 overlapping
offline checks. Eight MCP listing configurations matched. The reviewer's
additional ad hoc probes matched on 504 DSP buffers and 60 loudness reports.
The sealed ranking and byte counts matched as well. Use these commands for
the paired measurements. The cached loop is part of the preview run.

```powershell
Measure-Session edit --head 0d75b85 --held
Measure-Session sketch --head 0d75b85 --held
Measure-Session preview --head 0d75b85 --held
Measure-Session revisions --head 0d75b85
Measure-Session catalog --head 0d75b85
Measure-Session catalog --head 0d75b85 --held --pairs 13
Measure-Session requests --head 0d75b85 --held --pairs 13
Measure-Session requests --head 0d75b85 --held --pairs 3
Measure-Session guard --head 0d75b85 --pairs 3
Measure-Session agent --head 0d75b85 --held --pairs 3
```

Existing development Python, single-thread BLAS, separate alternating workers, explicitly pinned base and head. Times are milliseconds with inclusive Q1 / median / Q3.

| Workflow | #44 | Head | Median reduction | Wins | Gate |
|---|---|---|---:|---:|---|
| Held project transaction | 648.9 / 653.3 / 659.3 | 173.1 / 173.7 / 175.7 | 73.4% | 7/7 | PASS |
| Held house sketch | 2362.8 / 2387.3 / 2419.2 | 1738.4 / 1747.9 / 1771.1 | 26.8% | 7/7 | PASS |
| Held DnB preview | 1568.0 / 1611.5 / 1629.4 | 1170.4 / 1214.4 / 1227.8 | 24.6% | 7/7 | PASS |
| Jam revisions and export | 3755.7 / 3766.2 / 3821.8 | 2719.1 / 2728.4 / 2760.2 | 27.6% | 7/7 | PASS |
| Catalog through edit | 225.3 / 233.2 / 234.1 | 131.1 / 133.5 / 136.3 | 42.7% | 7/7 | PASS |
| Catalog with keyword | 219.6 / 221.3 / 224.1 | 207.5 / 210.9 / 216.6 | 4.7% | 11/13 | MISS |
| Held request search | 501.3 / 505.1 / 513.2 | 408.6 / 411.5 / 414.9 | 18.5% | 13/13 | PASS |
| Cached loop | 7.8 / 8.3 / 10.0 | 7.9 / 8.4 / 9.6 | −1.6% | 2/7 | MISS |

All listed workflow output checks matched across revisions. Transaction reader allocation fell from 268,444,422 to 32,859 bytes.

**Raw paired observations**, baseline/head in milliseconds, rounded to one decimal.

```text
Edit
674.6/173.7 660.7/171.1 651.9/174.0 657.8/177.5
653.3/191.0 645.9/173.0 643.1/173.1

Sketch
2414.7/1758.9 2345.9/1701.0 2327.8/1740.2 2379.6/1747.9
2427.9/1783.3 2387.3/1799.6 2423.6/1736.5

Preview
1708.1/1236.9 1638.9/1269.8 1611.5/1147.0 1551.3/1169.2
1620.0/1171.5 1575.4/1218.8 1560.7/1214.4

Revisions
3910.1/2781.4 3761.3/2728.4 3766.2/2707.2 3866.6/2753.4
3777.0/2767.0 3750.2/2717.4 3742.9/2720.8

Catalog
243.8/184.6 215.4/135.8 223.1/133.5 233.2/136.8
227.4/129.1 234.4/133.2 233.8/126.5

Catalog with keyword
242.7/232.9 224.1/234.2 225.8/210.9 223.6/216.6
219.7/222.3 226.3/207.5 221.3/215.6 222.7/210.9
215.1/212.3 218.8/207.2 220.6/206.5 218.1/207.0
219.6/207.8

Held requests
513.2/411.6 505.1/409.7 498.5/408.6 498.1/414.9
501.5/406.6 507.5/408.2 501.3/406.4 500.5/411.8
502.7/453.8 525.1/422.4 546.3/409.0 513.4/411.5
511.9/414.9

Cached loop
11.9/13.1 8.3/7.9 7.5/8.0 7.5/8.4
11.6/7.9 8.0/10.8 8.3/8.4
```

The earlier three-pair deterministic request check overlapped other offline work and yielded 535.2/537.0, 602.9/444.3 and 522.7/441.3. The timing claim uses the separate 13-pair series.

The full review of ea8c09a reproduced the previous 38 groups
(142/839 → 839/839), including 22/43 → 17/43 → 43/43 for adapter
contracts. It found the protocol 2 compatibility gap above. The reviewer
ran 1,765 offline cases, including reruns without conflicting environment
overrides. Additional ad hoc differential probes matched on 748 DSP outputs,
100 loudness reports, eight MCP listings and 18 search responses.
All 106 earlier archived series had consistent lengths and base revisions.
The paired measurements used the following commands. Both loop timings
come from the held preview command.

```powershell
Measure-Session edit --head ea8c09a --held
Measure-Session sketch --head ea8c09a --held
Measure-Session preview --head ea8c09a --held
Measure-Session revisions --head ea8c09a
Measure-Session catalog --head ea8c09a
Measure-Session catalog --head ea8c09a --held --pairs 13
Measure-Session requests --head ea8c09a --held --pairs 13
Measure-Session agent --head ea8c09a --held --pairs 3
Measure-Session guard --head ea8c09a --pairs 3
```

Existing Windows Python 3.12.10 environment, single-thread BLAS, separate alternating workers, explicitly pinned revisions throughout. Inclusive Q1 / median / Q3 in milliseconds.

| Workflow | #44 | Candidate | Median reduction | Wins | Gate |
|---|---:|---:|---:|---:|---|
| Held transaction | 652.7 / 654.5 / 658.6 | 176.8 / 177.5 / 182.3 | 72.9% | 7/7 | PASS |
| Held house sketch | 2543.3 / 2564.7 / 2612.0 | 1762.9 / 1823.6 / 1872.6 | 28.9% | 7/7 | PASS |
| Held DnB preview | 1618.3 / 1635.5 / 1693.8 | 1178.7 / 1205.5 / 1207.8 | 26.3% | 7/7 | PASS |
| Jam revisions and export | 3866.6 / 3907.3 / 3968.1 | 2829.5 / 2856.6 / 2924.4 | 26.9% | 7/7 | PASS |
| Catalog through edit | 216.2 / 225.2 / 250.6 | 135.9 / 142.6 / 153.6 | 36.7% | 7/7 | PASS |
| Catalog with keyword | 223.2 / 232.8 / 251.9 | 219.9 / 226.1 / 238.8 | 2.9% | 7/13 | MISS |
| Held request search | 506.6 / 511.8 / 525.5 | 413.0 / 417.1 / 435.9 | 18.5% | 13/13 | PASS |
| First loop | 528.0 / 536.0 / 551.8 | 460.9 / 474.7 / 507.9 | 11.4% | 6/7 | MISS |
| Cached loop | 8.2 / 8.6 / 10.2 | 7.9 / 8.3 / 9.6 | 3.6% | 5/7 | MISS |

All listed workflow output checks matched. Transaction reader allocation fell from 268,444,422 to 32,511 bytes. Jam worker peak fell from 415.9 to 299.4 MiB. DnB preview worker peak increased slightly from 427.3 to 428.3 MiB.

Three repeated context measurements showed unchanged 25,120-byte schemas, full responses shrinking from 384,559 to 267,902 bytes, and full text shrinking from 233,003 to 125,568 bytes. Held search text fell from 301,163 to 223,188 bytes. Serialized search responses fell 15.1%, below the 20% size gate.

Held retrieval remained 9/46 first and 18/46 top-three. Unknown-argument protection improved from 0/5 to 5/5 safe rejections, with the corrected operation succeeding on both revisions.

#### Raw observations for ea8c09a

Each pair is #44/candidate in milliseconds, in acquisition order.

```text
Transaction
664.4/176.9 662.7/168.1 651.9/184.7 654.6/176.6
654.5/192.6 645.2/179.9 653.4/177.5

House sketch
2549.7/1839.4 2564.7/1741.0 2536.8/1823.6 2482.0/1905.8
2625.3/1757.6 2598.8/1768.1 2654.5/2021.7

DnB preview
1718.2/1205.5 1703.3/1209.5 1625.5/1258.9 1635.5/1194.8
1684.2/1206.1 1611.2/1129.3 1561.7/1162.6

Jam revisions
4105.5/2954.9 3824.6/2945.8 3856.6/2814.1 3876.5/2805.4
3975.6/2903.0 3960.6/2845.0 3907.3/2856.6

Catalog
249.2/155.7 217.8/151.5 259.5/129.4 213.6/142.6
225.2/132.8 252.0/163.0 214.7/138.9

Catalog with keyword
260.3/238.8 216.3/207.9 236.1/224.1 253.3/210.5
223.2/206.6 232.8/257.8 251.9/219.9 224.2/226.1
243.3/227.7 227.2/242.8 262.3/455.2 222.6/224.9 219.0/230.8

Held requests
525.5/435.9 544.1/452.2 558.0/439.6 509.1/424.7
501.8/410.0 527.0/413.0 511.8/427.5 520.5/407.1
507.3/413.3 506.6/416.4 515.5/439.1 501.0/411.0 504.3/417.1

First loop
550.8/469.5 536.0/452.3 524.9/532.5 641.3/510.4
552.8/505.4 531.0/440.0 525.1/474.7

Cached loop
12.8/12.7 11.2/8.3 8.6/9.9 8.3/7.9
8.0/7.9 7.6/7.6 9.3/9.3
```

### Review of 205b68f

The next reviewer reproduced 158/875 → 875/875 and found an extra
failure outside that set. An unreadable sibling during the last limiter
check prevented any probe, yet automatic rollback changed Drive from
0.33 to 0.41. At the fader floor this was the only setter. At 0 dB it
followed an appropriate fader reset. See `--mix-scope` above.
Twenty additional loudness reports and sixteen DSP arrays matched.
The sealed results remained 9/46 first and 18/46 top-three.

The reviewer measured these workflows independently in the Windows dev
environment with one BLAS thread. Commands below use the pinned function
above. The preview comparison retained its first seven pairs when extended.
The two loop rows are part of the preview run.

```powershell
Measure-Session edit --head 205b68f --held
Measure-Session sketch --head 205b68f --held
Measure-Session preview --head 205b68f --held --pairs 13
Measure-Session revisions --head 205b68f
Measure-Session catalog --head 205b68f --pairs 13
Measure-Session catalog --head 205b68f --held --pairs 13
Measure-Session requests --head 205b68f --held --pairs 13
Measure-Session agent --head 205b68f --held --pairs 3
Measure-Session guard --head 205b68f --pairs 3
```

| Workflow | #44 Q1 / median / Q3 ms | 205b68f Q1 / median / Q3 ms | Change | Wins |
|---|---:|---:|---:|---:|
| Held transaction | 646 / 648 / 651 | 174 / 176 / 190 | −72.9% | 7/7 |
| Held sketch | 2451 / 2482 / 2633 | 1800 / 1828 / 1936 | −26.3% | 7/7 |
| Held preview | 1617 / 1681 / 1766 | 1199 / 1256 / 1354 | −25.3% | 13/13 |
| First loop | 559 / 575 / 625 | 453 / 476 / 544 | −17.4% | 11/13 |
| Cached loop | 8.2 / 8.3 / 9.1 | 8.3 / 8.9 / 9.3 | +7.5% | 6/13 |
| Revisions and export | 4326 / 4332 / 4888 | 2963 / 3104 / 3733 | −28.4% | 7/7 |
| Held requests | 517 / 550 / 572 | 423 / 432 / 444 | −21.5% | 13/13 |
| Catalog through edit | 241 / 254 / 340 | 138 / 144 / 174 | −43.1% | 13/13 |
| Held catalog through edit | 237 / 249 / 387 | 226 / 285 / 356 | +14.5% | 10/13 |

The cached loop and held catalog missed the timing gate. The latter had
a worse median despite ten paired wins. Ordered pairs in rounded ms follow.
Three context and validation pairs each reproduced 25,120 schema bytes,
384,611 → 267,954 response bytes and 0/5 → 5/5 safe rejections.

```text
Edit
650/172 645/176 651/174 648/174 646/217 678/178 646/201

Sketch
2380/1817 2584/1949 2466/1783 2435/1757 2482/1828 2681/1922 2723/1992

Preview
1743/1332 1875/1391 1766/1329 1737/1249 1840/1354 1860/1761 1681/1199
1617/1221 1671/1144 1665/1256 1591/1175 1581/1183 1608/1360

First loop
627/476 625/579 583/544 568/484 559/594 585/593 734/453
575/470 561/446 529/449 557/462 558/432 779/493

Cached loop
13.94/11.05 8.29/8.92 8.03/8.52 8.30/9.08 8.21/8.21 8.15/9.31 9.30/8.34
11.38/11.16 7.53/8.21 9.09/8.33 8.72/9.11 8.26/7.39 8.73/9.37

Revisions
6348/4231 4986/4620 4323/3104 4329/3236 4332/3011 3839/2856 4791/2916

Blind search
510/420 561/422 549/423 661/421 550/442 517/451 507/432
572/444 517/466 580/448 550/432 604/430 529/424

Catalog
312/189 254/144 218/128 252/163 220/135 254/159 242/141
918/144 607/174 340/188 398/186 219/137 241/138

Held catalog
248/246 249/221 219/207 228/235 237/210 247/226 226/294
411/285 463/408 387/473 419/356 385/364 373/309
```

### Review of 8d08fcc

The independent reviewer reproduced all 40 groups then available
(159/927 → 927/927), plus 144 matching DSP outputs, 36 matching full meter
reports and the 783-event FLP comparison. They found two more ways a
rollback could overwrite manual work. See the accepted audition and EQ
refusal tests above.

These are additional measurements on a shared Windows host, including
overlap with some regression workers. The two loops come from the preview
run. The first four workflows passed the timing gate. Catalog and request
timings varied too much to count as repeatable savings in this review.
The held catalog median got worse. Observations below are rounded.

```powershell
Measure-Session edit --head 8d08fcc --held
Measure-Session sketch --head 8d08fcc --held
Measure-Session preview --head 8d08fcc --held --pairs 13
Measure-Session revisions --head 8d08fcc
Measure-Session requests --head 8d08fcc --held --pairs 13
Measure-Session catalog --head 8d08fcc --pairs 13
Measure-Session catalog --head 8d08fcc --held --pairs 13
```

| Workflow, Q1/median/Q3 ms | Main | 8d08fcc | Wins | Gate |
|---|---:|---:|---:|---|
| Held FLP edit | 664/674/704 | 171/174/176 | 7/7 | PASS |
| Held sketch | 2393/2414/2452 | 1787/1845/1884 | 7/7 | PASS |
| Held preview | 1686/1746/1884 | 1267/1379/1607 | 13/13 | PASS |
| Jam revisions | 4786/5121/5505 | 3417/3529/3949 | 7/7 | PASS |
| First loop | 548/572/663 | 499/543/592 | 11/13 | MISS |
| Cached loop | 8.2/9.7/10.1 | 8.4/8.8/10.4 | 7/13 | MISS |
| Held requests | 713/889/927 | 554/669/755 | 12/13 | MISS |
| Catalog through edit | 291/393/566 | 180/240/418 | 12/13 | MISS |
| Held catalog through edit | 347/356/534 | 305/402/520 | 7/13 | MISS |

Raw milliseconds in pair order, #44 first and 8d08fcc second in each group.

```text
edit
699 665 663 709 674 653 710
170 172 176 177 174 176 171

sketch
2388 2492 2414 2390 2397 2439 2466
1856 1758 1796 1928 1777 1911 1845

preview
1606 1686 1718 1721 1673 1660 1797 2054 1884 1746 1815 2346 2370
1308 1221 1293 1261 1267 1258 1379 1549 1394 1607 1803 1646 1680

revisions
4965 5260 5751 4607 4533 5121 5793
3344 3028 3894 3491 4003 3529 4514

first loop
544 579 554 544 565 548 523 661 737 663 572 760 808
592 543 455 499 477 448 523 502 568 626 700 612 587

cached loop
10.1 9.7 8.0 10.1 9.4 7.8 8.3 13.6 10.1 8.2 7.7 10.3 10.4
14.9 7.6 7.7 8.8 8.0 8.6 10.4 11.0 10.1 10.0 8.6 13.2 8.4

held requests
889 933 909 1007 973 927 920 696 803 611 557 825 713
755 747 791 669 1316 522 681 548 801 485 554 572 618

catalog
263 279 313 267 291 391 393 566 570 498 598 696 562
190 154 171 166 180 237 240 418 419 307 342 457 984

held catalog
534 478 547 580 462 347 563 313 356 355 349 312 336
489 402 1053 695 520 359 608 461 323 305 290 257 300
```

### Review of dbc124b

A separate reviewer tested the complete diff against #44. The two
rollback findings are reproduced under `--unrelated-fx` and
`--track-refusal` above. The reviewer also matched 224 DSP arrays,
80 multichannel meter fixtures, 32 and 48 kHz WAVs and an independent
four-bar project transaction after normalizing temporary kit paths.
The default, full and lean catalogs had identical schemas and annotations
for 15, 292 and 65 tools. These were offline checks on Windows.

With the environment at the top of this report, run the following in PowerShell.

```powershell
function Measure-Review { .venv/Scripts/python.exe scripts/measure_workflows.py --base $base --head dbc124bba3408c05d9a2983bae42853a8ad31927 @args }
Measure-Review edit
Measure-Review edit --held
Measure-Review sketch
Measure-Review sketch --held --pairs 13
Measure-Review preview --held --pairs 13
Measure-Review revisions --pairs 13
Measure-Review catalog --pairs 13
Measure-Review catalog --held --pairs 13
Measure-Review requests --held
```

Q1 / median / Q3 in milliseconds. Early runs overlapped offline regression
tests on the shared machine. Noisy series keep the initial seven pairs.
The held catalog was slower through the edit despite a faster listing.
The held sketch missed both the percentage and spread requirements.

| Workflow | Base | Head | Wins | Gate |
|---|---|---|---:|---|
| Edit | 697/725/739 | 157/163/203 | 7/7 | PASS |
| Edit held | 818/890/1081 | 218/231/344 | 7/7 | PASS |
| Sketch | 2308/2335/2388 | 1924/1959/1982 | 7/7 | PASS |
| Sketch held | 3094/3219/3863 | 2304/2913/3281 | 11/13 | MISS |
| Preview held | 1607/1735/2000 | 1209/1348/1425 | 13/13 | PASS |
| Jam revisions | 4542/4779/4974 | 3155/3331/3505 | 11/13 | PASS |
| Catalog through edit | 229/238/268 | 137/165/193 | 10/13 | MISS |
| Catalog held through edit | 228/231/264 | 227/242/250 | 6/13 | MISS |
| Requests held | 694/712/724 | 522/537/560 | 7/7 | PASS |

Raw observations in pair order, rounded milliseconds, base/head.

```text
edit
752/194 725/158 725/156 673/163 706/212 797/155 688/215

edit held
1206/212 890/231 757/255 1110/224 1053/432 823/571 813/199

sketch
2439/1890 2335/1997 2336/1926 2331/1967 2546/2153 2249/1959 2285/1921

sketch held
2459/2062 2362/1856 3218/3052 5832/3281 3863/3101 5405/4931 5607/6831
2946/3807 3094/2284 3219/2467 3126/2913 3789/2558 3456/2304

preview held
3331/1650 2368/1420 1847/1425 1735/1167 2268/1535 1771/1348 2000/1477
1698/1362 1724/1166 1604/1224 1607/1139 1606/1254 1541/1209

revisions
13123/3295 4294/13901 4779/3331 4830/5662 4696/2975 5007/3432 4870/3210
4974/3755 4339/2978 4542/3155 4280/3342 5711/3505 4750/3068

catalog
304/184 268/165 238/261 270/139 224/192 229/235 233/137
343/443 223/129 227/165 249/136 257/137 236/163

catalog held
287/250 264/271 231/245 228/277 230/227 226/209 231/246
267/242 335/224 231/280 236/238 223/229 226/209

requests held
728/566 707/553 720/537 681/526 712/663 965/483 662/519
```

### Review of 4c12c28

The independent reviewer confirmed both mix fixes in 18 additional
combinations with simulated FL controls. Eighty DSP and meter comparisons
and seven catalogs matched. The rejected commit finding above prompted
the new history tests. Reproduce the timing checks with the setup above.

```powershell
function Measure-Review { .venv/Scripts/python.exe scripts/measure_workflows.py --base $base --head 4c12c2895f6ce0c617e8876bc2bbc53639b88010 @args }
Measure-Review edit --held
Measure-Review preview --held --pairs 13
Measure-Review requests --held
Measure-Review guard --pairs 3
```

Inclusive quartiles and medians are in milliseconds.

| Held-out workflow | Base Q1 / median / Q3 | 4c12c28 Q1 / median / Q3 | Wins | Result |
|---|---:|---:|---:|---|
| Saved-project edit | 1918 / 2064 / 2184 | 415 / 440 / 557 | 7/7 | −78.7%, pass |
| Preview | 2986 / 3224 / 3735 | 2281 / 2424 / 2635 | 13/13 | −24.8%, pass |
| First loop | 1084 / 1118 / 1311 | 858 / 904 / 1059 | 13/13 | −19.2%, pass |
| Cached loop | 24 / 33 / 41 | 27 / 31 / 57 | 7/13 | **Miss** |
| Request search | 1196 / 1204 / 1277 | 944 / 960 / 985 | 7/7 | −20.2%, pass |

Edit and preview output hashes matched. Search retained 9/46 first choices and 18/46 top-three choices. Text bytes fell 25.89%, wire bytes fell 15.12%, below the 20% wire threshold. Unknown-argument safety improved from 0/5 to 5/5 in all three pairs, with the corrected operation retained.

Raw paired observations, base/head in milliseconds, rounded to the nearest millisecond:

```text
Edit     2788/575 2284/601 2064/538 1930/405 1871/381 1906/425 2085/440
Preview  14939/7522 2921/2348 3219/2348 4156/2635 3633/2761 3735/2424
         3224/2860 4051/2568 3334/2281 3048/2511 2986/2164 2900/2231 2957/2105
First    8265/7440 1094/930 1043/780 1311/981 1435/1059 1302/1084
         1089/858 1504/1126 1174/842 1084/894 1069/795 1007/867 1118/904
Cached   19/27 24/71 36/34 43/57 119/85 62/31 20/31 28/79 41/38
         33/27 18/21 41/11 32/14
Search   1293/1012 1204/1009 1194/921 1192/949 1198/960 1262/961 1543/939
```

The reviewer reported a busy host and a change of worker scheduling priority from below normal to normal during the initial runs. Retain the extreme first preview pair. Treat these observations as a sensitivity check only.

### Results that did not generalize

* The initial Jam comparison passed. A separate repeat at 076ba60 on a busy machine
  (`revisions-frozen`) **failed** at 13,110 [10,563–18,873] → 13,163
  [7,752–13,708] ms, 5/7 wins. Its peak was 414.5 → 294.9 MiB and CPU
  9,938 → 7,938 ms. After review we ran 13 new pairs with the strengthened
  digest. This is a separate series, not an extension or a pooled estimate.
  The new peak was 415.5 → 294.5 MiB. The time benefit is workload dependent.
  The roller preview passed narrowly on repetition (`preview-frozen`).
* Repeating the sketch in the isolated temp layout gave 2,945 [2,878–3,086]
  → 2,321 [2,286–2,407] ms, 7/7 wins. Early patch comparisons were 362 → 78
  and 411 → 72 ms, then 419 → 88 and 334 → 68 ms after review. The table
  uses the repetitions with a layout checksum listed above. The checksum is checked
  against a separate live read after timing on the new version. All versions
  do that read. Other than timestamps and the new checksum, every field must
  match at the original file precision. The first triples with that checksum took 400 → 82 → 79 and
  382 → 64 → 65 ms. The next reruns took 459 → 95 → 97 and 380 → 75 → 77 ms.
  After identity validation the two patch comparisons took 330 → 69 → 68
  and 303 → 62 → 61 ms. The four- and two-track checkpoints first took
  485 → 226 and 273 → 174 ms. With the original bridge the next triples took
  402 → 219 → 184 and 256 → 128 → 131 ms. Their digests match the earlier trials.
  With the refreshed bridge and post-edit project the next triples took
  488 → 221 → 248 and 292 → 176 → 166 ms. The EQ round trip took 634 → 317 →
  387 ms. Guarding later batches cost 70 ms. Restore alone took 201 → 243 ms.
  After the fifth review, the corresponding triples took 721 → 371 → 357,
  368 → 190 → 194 and 754 → 442 → 451 ms. Restore alone took 228 → 288 ms.
  The EQ repeat after the sixth review took 507 → 293 → 301 ms, with
  restore alone at 149 → 194 ms. After the seventh review checkpoints took
  417 → 185 → 204 and 264 → 142 → 131 ms, patch saves 368 → 81 → 73 and
  330 → 66 → 62 ms and the EQ round trip 542 → 318 → 325 ms. EQ and
  3x Osc digests matched the fifth review repeats. Earlier fixture runs
  differed across projects and matched within each comparison. These compare server
  versions on one bridge. They do not measure changing the bridge itself.
  In the comparison with 22e7d32 as the middle version, checkpoint
  medians were 354 → 172 → 169 and 209 → 112 → 114 ms, patch medians
  273 → 55 → 57 and 270 → 52 → 55 ms. Maps took 255 → 83 → 81 and
  278 → 120 → 123 ms, the EQ round trip 442 → 266 → 273 ms. All eight
  comparisons matched output digests and required no extra exchanges
  versus 22e7d32. None of the incremental differences passes the timing rule.
  With 5ab853e as the middle version, patch saves took 340 → 71 → 68 and
  327 → 65 → 66 ms. The number of values matching FL exactly increased
  from 17 to 36 on EQ 2 and from 16 to 18 on Fruity Limiter. The median
  JSON file grew from 1,205 → 1,293 → 1,482 and 1,229 → 1,317 → 1,339
  bytes including timestamps. Median peak stayed at 33.9 MiB. Worker CPU
  was 94 → 63 → 78 ms on both fixtures. The incremental timing differences
  do not pass the gate. The revised driver requires exact candidate values.
* After the adapter fix we repeated all three native plugin comparisons.
  The medians for #44 → 2ec9f5b → 32f9fa8 in ms were 301 → 66 → 62 and
  291 → 54 → 57 for patch saves, 291 → 92 → 94 and 340 → 134 → 135
  for the two-call maps. Saving, restoring and checking EQ 2 took
  508 → 292 → 310. The restore alone cost 151 → 191 → 204, including
  one extra exchange versus #44. The complete tasks all passed against
  #44. None of the incremental changes cleared the timing gate. Median
  worker peak differed from 2ec9f5b by at most 0.1 MiB. Three further
  triples on 3x Osc again applied 104 → 114 → 114 controls with 68 →
  114 → 114 exact saved readings. All input and output hashes matched.
  See `*-adapters` in the archive for quartiles, wins and observations.
* The next eight native comparisons (`*-addresses`) tested #44 →
  231ee69 → 4c5e12e. The four-insert checkpoint took 357 → 173 →
  169 ms and the two-insert checkpoint took 208 → 116 → 115 ms.
  Saving EQ 2 and Limiter took 287 → 59 → 59 and 267 → 52 → 53 ms.
  Mapping EQ 2 and 3x Osc twice took 264 → 87 → 85 and 283 → 120 →
  121 ms. EQ 2 backup, restore and verification took 493 → 282 → 278 ms.
  The restore alone cost 141 → 185 → 181 ms (slower in all 13 pairs
  versus #44). The native 3x Osc applied 104 → 114 → 114 values with
  68 → 114 → 114 exact readings in each of three trials. No new timing
  gain versus 231ee69 qualified. All seven timed complete workflows
  passed against #44. Median peak went up by at most 0.2 MiB versus
  #44. The four-insert worker used 47 → 63 ms of CPU versus #44.
* After the format and limiter fixes, eight native comparisons
  (`*-formats`) tested #44 → 2e62a72 → 611f223. Checkpoints took
  531 → 276 → 269 ms for four inserts and 285 → 144 → 155 for two.
  Saving EQ 2 and Limiter took 430 → 94 → 85 and 332 → 65 → 68 ms.
  Two successive maps took 384 → 130 → 131 ms on EQ 2 and 650 → 293
  → 362 on 3x Osc. That last worker showed substantial contention.
  The second call alone missed the gate against #44 (231 → 142 ms,
  11/13 with overlapping quartiles). EQ 2 save through verification
  took 867 → 504 → 502 ms, including 257 → 324 → 324 for restore
  alone. The extra verification costs one exchange during restoration.
  The median worker peak grew by at most 0.3 MiB versus #44. All
  seven complete timed tasks passed against #44, none against 2e62a72.
  All three 3x Osc trials applied 104 → 114 → 114 controls with
  68 → 114 → 114 exact readings and no drift after reset.
* After the adapter contract fixes the `*-contracts` comparisons
  tested #44 → 0d75b85 → 66522e3. Checkpoints took 360 → 176 → 174 ms
  for four inserts and 211 → 120 → 118 for two. Saving EQ 2 and
  Limiter took 287 → 58 → 57 and 272 → 53 → 51 ms. Two successive
  maps took 350 → 124 → 117 on EQ 2 and 441 → 205 → 201 on 3x Osc.
  The full EQ 2 round trip took 546 → 313 → 333 ms, including
  179 → 205 → 224 ms for restore alone. All seven complete timed
  workflows passed against #44. None passed against 0d75b85.
  The three additional 3x Osc comparisons matched 68 → 114 → 114
  values exactly with no drift after reset. Median worker peak grew
  by up to 0.3 MiB versus #44. CPU for the four-insert checkpoint
  rose from 47 to 63 ms, and for 3x Osc restore including verification
  from 156 to 219 ms in three observations.
* The `*-rpc-count` repeat used #44 → ea8c09a → aba5410. Native FL
  supplies totals directly, so the new fallback did not run in these
  timings. Four-insert checkpoints took 372 → 173 → 179 ms and two
  inserts took 220 → 121 → 121. Saving EQ 2 took 280 → 57 → 60 ms
  and Limiter took 278 → 51 → 52. Two consecutive maps took
  261 → 85 → 84 on EQ 2 and 287 → 129 → 124 on 3x Osc. The full
  EQ 2 round trip took 456 → 270 → 300 ms including 137 → 177 → 201
  for restore. The last version was slower in 12/13 round trips
  against ea8c09a (+11.5%, +31 ms). None of the seven changes against
  ea8c09a met the timing threshold in either direction. All seven
  complete workflows passed against #44. Median peak grew by up to
  0.2 MiB. Four-insert CPU rose from 63 to 78 ms and CPU for the three
  3x Osc round trips rose from 109 to 156 ms. Those trips matched
  68 → 114 → 114 readings exactly. The separate sixth adapter trial
  in `check_session_live.py` exercised the missing RPC method.
* To profile again set `$env:FLMCP_BENCH_PROFILE='1'` only for
  `Measure-Session edit --pairs 1`, `Measure-Session sketch --pairs 1`,
  `Measure-Session revisions --pairs 1` or `Measure-Session requests --pairs 1`.
  The profiles include imports outside the individual timed regions. The
  remaining work includes file open, fsync and event decoding for transactions,
  generator synthesis and oversampling for previews, FFT and file flush for
  Jam, and fuzzy matching for discovery. Removing synchronization or changing
  the DSP was outside the acceptable tradeoffs. Detecting a closed FL before a
  MIDI wake could save two probe deadlines during commit and rollback. A stale
  heartbeat or a failed process query cannot prove that unsaved work is safe.


### Local checks

On [Windows 3.12](https://github.com/geezoria/FLStudioMCP/actions/runs/52196012593/job/161406528834)
the DnB sketch took 6,558 ms against 6,000 ms in the parallel step. All four
styles now run in the existing serial timing step with both budgets unchanged
(6 s create and 3 s render). This isolates them from pytest workers. It does
not establish what slowed that runner. To model a machine without factory
presets, `sketch-fallback` runs the same DnB dry run and build with the
generated kit. All 13 pairs match on kit and preview WAVs, audit and parsed
FLP. Local Q1 / median / Q3 in milliseconds were 1,352 / 1,447 / 1,602 →
1,362 / 1,411 / 1,446 for the session (9/13 lower), 1,312 / 1,391 / 1,446 →
1,320 / 1,341 / 1,381 for creation (9/13) and 407 / 436 / 489 → 366 / 372 /
398 for render (12/13). Even the render's 14.71% reduction misses the timing
rule. Worker peak fell from 360.5 to 141 MiB. The archive retains all pairs,
including the initial seven with a 3% slower session median.

On [macOS 3.12 at f2b4ca0](https://github.com/geezoria/FLStudioMCP/actions/runs/52206976546/job/161441639190)
one of six sample searches took 26.44 ms against a 25 ms limit. The search
implementation, test and synthetic corpus generator are unchanged from #44.
The same test passed on Windows. The log does not establish a cause. No
threshold or test was changed in response.

The [Windows 3.13 second shard at 1d4a237](https://github.com/geezoria/FLStudioMCP/actions/runs/52230348922/job/161516497301)
timed out after 15 s starting PowerShell in the CLI argument quoting test.
The test, quoting code and CI invocation match #44. The isolated test
passed on local Windows with Python 3.13.12 against both source revisions
and on 3.12.10 against 1d4a237. CI used 3.13.17. The cause remains unknown.
The test and deadline are unchanged.

The [Windows 3.10 first shard at 1430680](https://github.com/geezoria/FLStudioMCP/actions/runs/52256199295/job/161598768130)
hit the same 15 s timeout in the parallel step with 2,462 passes and 24 skips.
The isolated quoting test took 0.18 s on each clean source archive of #44
and 1430680 using Windows, Python 3.10.22 and pytest 9.2.0. This does not
reproduce the runner's concurrent load. Run
`python -m pytest --durations=1 tests/test_mp5_copilot_ux_oddmeter_mcpb.py::test_cli_quote_shell_arg_win32_powershell_inert_and_rejects_control_chars`
on each checkout with its own source on the import path.

At 205b68f [Windows 3.10](https://github.com/geezoria/FLStudioMCP/actions/runs/52290034352/job/161711061911)
returned a permission error on one of four concurrent synthetic model
loads and [Ubuntu 3.10](https://github.com/geezoria/FLStudioMCP/actions/runs/52290034352/job/161711061944)
averaged 30.91 ms over five sample searches with a 25 ms limit. Neither
test nor its underlying implementation changed from #44. The two tests
passed in all seven alternating local pairs on Windows Python 3.10.22
and both versions passed 100 separate fixture repetitions of the model
test. Neither runner failure has an established cause. Repeat with
`python scripts/check_runner_replay.py` in the dev environment. It uses
the current interpreter on both archived revisions. The script also
passed all 14 test invocations and both sets of 100 fixture repetitions
on Windows Python 3.12.10. These are repeated observations on the same
two fixtures. They do not measure a failure probability on hosted runners.

With the dev environment active and FL closed, the local non-timing suite at dbc124b
passed 5,321 tests and skipped five. All 24 timing tests passed with the
original budgets. Both Windows shard filters and timing splits
combined produced the same 5,350 distinct, case-sensitive test IDs once each.
The earlier split had 4,399 passes, five skips and 20 timing tests. Four
cases moved and 926 new regression tests were added. The first run with
scratch FL open had 12 failures. Stale batch
fixtures and the file length guard needed fixes. Four failures in offline
commit, rollback and related trajectories also disappeared with FL closed.
Those tests can encounter the real unsaved-work guard. No real project was
used. The live checks above are separate. The remaining checks passed,
including 100/100 FLBench tasks, 30/30 offline trajectories and 72 Node tests.

The two recovery fixes add 32 cases. The focused run on 9a08156 passed
767 tests across mixer recovery, bridge handlers, mix checkpoints and
convergence. The two Windows shard filters and timing splits at c61dfa4
cover exactly the 5,382 distinct IDs collected from the source distribution
(2,971 + 9 and 2,387 + 15). The five measurement tests in that distribution
also passed. See the pull request for the final full-suite and CI results.

The 14 history cases bring the source distribution to 5,396 unique tests
on 6267d1e. Both Windows halves together collected the same set once each
(2,971 + 9 and 2,401 + 15). The focused transaction and path checks
passed 311 tests with two skips. The live write suite passed 177 checks
on the Basic template and 186 with 3x Osc and the effects loaded. Neither
run had the audible roles required for the balance check.

Run `.venv/Scripts/python.exe scripts/check_sdist_tests.py` with the uv build
dependencies cached. The unpacked #44 source distribution collected 4,324
tests from both launchers. At 5ab853e, console pytest collected 4,739 and
exited with an import error, while `python -m pytest` collected 4,744.
Shipping the repository's root conftest restores the same import path and
module isolation in the source distribution. Both launchers collected
the same 4,769 IDs and passed all five measurement tests at 728ff40.
With the design rollback tests both collected 4,787 and passed all five at 3f1e690.
With linked controls and exact ceiling checks both collected 4,815
and passed all five at d9170b1.
With dispatch and Master layout checks both collected 4,854 and passed all five at fa32c96.
With publication and variation recovery tests both collected 4,907 and passed all five at e971c20.
With callback and getter tests both collected 4,959 and passed all five at 1f5ce32.
With sparse adapter and EQ readback tests both collected 5,017 and passed all five at f181619.
With adapter integration and slot discovery tests both collected 5,093 and passed all five at 4c5e12e.
With legacy page formats, limiter and iterative tests both collected 5,189 and passed all five at 611f223.
With the adapter contract tests both collected 5,232 and passed all five at 66522e3.
With the protocol 2 count tests both collected 5,268 and passed all five at aba5410.
With the scoped recovery tests both collected 5,320 and passed all five at 5f09936.
With the accepted-audition and EQ refusal tests both collected 5,350
and passed all five at 4ddc1f2.
The rest of the suite ran in the checkout. The wheel is unaffected.

```powershell
.venv/Scripts/ruff.exe check .
.venv/Scripts/python.exe -m pytest -n 4 --dist loadfile -m "not timing"
.venv/Scripts/python.exe -m pytest -m timing
.venv/Scripts/python.exe -m py_compile fl_bridge/device_FLStudioMCP.py
.venv/Scripts/python.exe scripts/gen_tools_doc.py --check
.venv/Scripts/python.exe scripts/check_docs_sync.py
.venv/Scripts/python.exe scripts/run_flbench.py --strict
.venv/Scripts/python.exe scripts/eval_agent_trajectories.py --offline --strict
.venv/Scripts/python.exe scripts/check_blind_trials.py
node --test tests/js/session_console.test.mjs
```
