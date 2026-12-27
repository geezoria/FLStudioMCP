# Completing a session faster, round two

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
