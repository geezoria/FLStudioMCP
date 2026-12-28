# Paired producer workflow measurements

These are the first pass results. For the [second pass](second-pass.md), always
override the historical default with `--base 6439e768733058a52e22dc31956e342161cf8e50`.

Run from the root of a full checkout with the same dev environment on both sides.
On Windows use `.venv/Scripts/python.exe` for `python`. Use the same audio dependencies
and set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` as in CI.
The harness archives the selected Git revisions, checks the imported package path
and alternates base/head then head/base in fresh processes. By default the base is
`b5b31c7a7e622130e8ed2efbbec019845a03f7f9` (main at the start), the head is your
working tree. Override either with `--base REV` or `--head REV`. Use `--held` for
a different input, `--verbose` for the baseline results, `--solo` for just one version.

## Decision rule

Before changing the code I set a minimum of 15% **and** 50 ms lower wall time,
non-overlapping interquartile ranges and a win in at least six of seven pairs.
For context, at least 20% fewer serialized bytes with the requested information
intact or a whole call saved. For discovery, at least 20 percentage points more
correct first results on held-out requests and no lost correct results among
the mixed controls. Counts and bytes use three pairs. Quartiles use inclusive
linear interpolation. Process peak working set includes imports and fixture
construction. It is a cost check, not an attribution of memory to one function.

## Triage on unmodified main

These are single exploratory observations on Windows, used only to set priorities.
The script ran from outside the checkout with `--base work --solo --pairs 1`
before the first commit. Rerun with `python scripts/measure_workflows.py CASE --solo --pairs 1`.
The machine is shared, so the paired results below carry more weight.

| Priority | Workflow | First observation | Confidence, effort and reason |
|---|---|---|---|
| 1 | `live` | 2,099 ms, 25 exchanges | High, small. Two complete stock parameter pages could replace per-control reads. |
| 2 | `agent` session health | 97,405 B with 128 cached notes | High, small. Every startup can repeat both representations of the score. |
| 3 | `agent` discovery | 8/18 first results, 5/12 controls | Medium, moderate. Several domains share almost identical verbs. |
| 4 | `jam` | 701 ms to upload and transcribe 16 s | High, small. Repeated Python loops over the same pitch transitions. |
| 5 | `release` | 2,620 ms for two masters | Medium, moderate. Repeated true-peak scans over four-times oversampled stereo audio. |
| 6 | `preview` | 1,931 ms first loop, 156 ms cached, 6,541 ms preview | Medium, higher. Several DSP, synthesis and analysis stages. Cache invalidation must see local edits. |
| 7 | `startup` | 618 ms isolated install, 2,877 ms spawn through tools/list, first search 502 ms / 13,284 B | Medium, higher. Cold imports, catalog registration, search indexing. First connection only. |
| 8 | `analysis` | 2,272 ms first loudness, 550 ms EQ plan, 1,097 ms critique | Medium, higher. First SciPy import is included, several algorithms would have to change. |
| 9 | `agent` catalog | 24,948 B for 15 tools | Low, high. Omitting action enums or argument hints risks more retries. |

The isolated installer copies the bridge to a temporary user folder with no client
or MIDI registration. No package download or FL launch is timed. The first search
is a real stdio round trip. CI time is a developer cost with no demonstrated producer
or agent bottleneck here. CI already shards Windows and runs tests in parallel.

## Live verification

Use a disposable FL project with Parametric EQ 2 followed by Fruity Limiter on
Master and just Parametric EQ 2 on insert 1. Leave both EQs at their default
settings. Start one FL instance with the matching bridge. `live` only reads,
including a warm-up ping before the timer. Changing the effects while the test
runs invalidates it. The live test here used Windows FL 26.2.3 API 46.

| Command after `python scripts/measure_workflows.py` | Main Q1 / median / Q3 ms | Head Q1 / median / Q3 ms | Exchanges | Peak MiB medians |
|---|---|---|---|---|
| `live` | 1510 / 1705 / 2241 | 133 / 153 / 186 | 25 → 2 | 70.4 → 70.0 |
| `live --held` | 952 / 975 / 1251 | 131 / 139 / 144 | 16 → 2 | 70.1 → 70.3 |

Both won 7/7 and matched the full readback digest. This times the read phase of
the fit. The second case exercises the other reader, without width calibration.
One exchange still discovers slots, the second depends on those results. The
tradeoff is reading extra parameters inside FL. Incomplete pages fall back to
targeted reads. Retaining a MIDI handle across clients or caching slot assignments
would complicate port ownership or risk stale results after manual edits.

## Agent workflows

`python scripts/measure_workflows.py agent --pairs 3` uses an in-process MCP 2
client in compact mode. Its offline status and capabilities are fixed. The actual
piano-roll cache and both text and structured representations count towards bytes.
Installation paths affect absolute sizes. No token count or model success is inferred.

| Cached notes | Default B | With `include_notes=False` B | Change | Compact tools/list B |
|---|---|---|---|---|
| 128 | 97,405 | 1,849 | −98.10% | 24,948 → 25,120 |
| 511 (`--held`) | 384,523 | 1,849 | −99.52% | 24,948 → 25,120 |

Zero IQR for all sizes. The default still returned the full array on each side.
The short form keeps diagnostics and metadata, reports the number omitted and
still reads the local file. Clients must opt in. The prompt and server instructions
recommend it for health checks. Asking for the actual score still costs the full
response. The remaining bytes mostly carry diagnostics and duplicated MCP data.
Advertising the new option increases the compact catalog by 172 B (0.69%).

The first search result must name the expected flat tool. For routed tools its
action must be in the advertised router enum. The ten direct discovery
controls require the tool in `tools/list` and enabled for direct calls in the
result. No external model was used. Repetition checks determinism. It does
not estimate sampling uncertainty across users.

| Requests | Before | After | Absolute change |
|---|---|---|---|
| Six operations × three domains | 8/18 | 18/18 | +55.6 pp |
| Alternate wording (`--held`) | 12/18 | 18/18 | +33.3 pp |
| Independent wording (`--held`, blind) | 3/18 | 8/18 | +27.8 pp |
| Mixed controls | 5/12 | 8/12 | +25.0 pp |
| Additional review regressions | 5/5 | 5/5 | 0 pp |
| Second review, specialized queries | 4/4 | 4/4 | 0 pp |
| Third review, compound edits | 3/3 | 3/3 | 0 pp |
| Fourth review, qualified requests | 12/12 | 12/12 | 0 pp |
| Fifth review, instructions | 3/3 | 3/3 | 0 pp |
| Fifth review, server capabilities | 4/4 | 4/4 | 0 pp |
| Sixth review, explicit totals | 4/4 | 4/4 | 0 pp |
| Seventh review, session capabilities and extras | 6/6 | 6/6 | 0 pp |
| Eighth review, project metadata reports | 3/3 | 3/3 | 0 pp |

Review caught two errors in the first evaluation. The fader setter expects
an absolute target, so the control now asks for −2 dB instead of a relative
decrease. Both revisions still pass that request. Five additional queries
about bulk edits, chains, checkpoints and plugin UI regressed on the first
implementation. Narrowing the collection boost recovered all five. They are
reported separately from the original 12. A second review found four more
regressions involving the plugin GUI, FPC pads, plugin intents and gain staging.
Generic lists and counts now yield to normal search when the request names
another object. Run `python scripts/measure_workflows.py agent --held --pairs 3 --base a7c20c7`
to reproduce the repair (0/4 → 4/4). A third review caught three more cases
where a single setter displaced instrument loading, bulk edits or organizing
tracks by role. The edit boost now requires a single target and operation.
Run `python scripts/measure_workflows.py agent --held --pairs 3 --base 2e09123`
to reproduce that repair (0/3 → 3/3).

A fourth review found that words such as “mute” in a request to read pad flags
or preview a change could still promote a setter. Edits now have to match a
complete, direct command. The new rules leave qualified requests to ordinary
search. Run `python scripts/measure_workflows.py agent --held --pairs 3 --base 1f3acce`
to check all 12 cases (0/12 → 12/12). The narrower rule also lost one previous
gain on the independent set, a request to solo a lane identified by a descriptive
name. The score fell from 9/18 to 8/18, still five more correct than main.

A fifth review found that generic search stopwords hid edit verbs in instructions
such as “show me how to add effects”. Read recognition now ignores only a small
set of filler words. The shorter ping description had also lost terms used to
find the server's capabilities. Restoring some of those terms recovered the
first four capability queries. Run
`python scripts/measure_workflows.py agent --held --pairs 3 --base 73edf05`
for both repairs (0/3 → 3/3 and 0/4 → 4/4).

A sixth review caught four requests for totals where “show” or “list” promoted
a list of named tracks. The default lists can omit unnamed lanes and inserts.
Explicit totals now take precedence over listing verbs. Run
`python scripts/measure_workflows.py agent --held --pairs 3 --base 03bc70e`
to check that repair (0/4 → 4/4).

A seventh review found six more queries about the current session, optional
extras and capture backends where shortening the ping description changed
the first result. Search indexes tool descriptions. I restored the original
wording and described the new option in its parameter schema. Run
`python scripts/measure_workflows.py agent --held --pairs 3 --base e5a2d96`
to check that repair (0/6 → 6/6).

An eighth review found that mentioning metadata in the new ping option's
help text displaced the project metadata tool. Parameters marked as response
options keep their full schema and help but contribute no search terms. Run
`python scripts/measure_workflows.py agent --held --pairs 3 --base 0309d49`
to check that repair (0/3 → 3/3).
All 44 review cases are regression controls and do not count as new gains.
The driver also clears any inherited journal path and disables journal persistence
in worker processes.

All counts had zero IQR. No correct control was lost. The first two sets were
written with the initial harness. A separate agent supplied the third without
seeing the search code, benchmark or proposed ranking rule. It includes more
implicit verbs. Its misses remain in the score.
Ranking itself adds no catalog entries or parameters. Peak memory in the
held-out comparison after review was 92.7 → 90.8 MiB. This rule only gives an intent
boost when the collection is explicit. Slang, filters and complex requests may
still need another search. It does not execute the top result.

## Jam takes

`python scripts/measure_workflows.py jam` posts a seeded stereo WAV through the
real loopback HTTP server after its usual preload. The timer includes transfer,
analysis, writing the take and reading the response. The driver compares the
returned take against the saved one and checks the same digest on every run.
The input is a gated oscillator with drift, vibrato, noise and isolated peaks.
The default uses a 16 s melody at 44.1 kHz. `--held` uses 24 s of lower-pitched
audio at 48 kHz, submitted as bass. This is a regression check on two signals.
It cannot measure pitch accuracy on real singers.

I first vectorized the search across pitch bins. To reproduce this stage, run
`python scripts/measure_workflows.py jam-path` with and without `--held`.
The driver disables blocking for the optimized worker by using one large block. On the melody this **failed**
the threshold (827 → 839 ms, IQR 764–937 → 621–1335, 4/7). The bass take
improved from 1550 to 853 ms (1386–1738 → 825–1026, 6/7). Peak memory was
unchanged. Profiling pointed to the full-frame FFTs in YIN. I then limited
temporary storage to 128 frames at a time. The combined version is below. The bass input had already been inspected at
this point, so it is a repeat check on this second change. An additional
`jam-fresh` evaluation used a previously unseen mono 20 s harmonic sweep at
32 kHz with gated breath gaps after both changes and the float32 tie fix.

| Command suffix | Before Q1 / median / Q3 | After Q1 / median / Q3 | Lower | Interpretation |
|---|---|---|---|---|
| `jam`, ms | 739 / 1186 / 1322 | 435 / 495 / 581 | 5/7 | Failed the pair rule. No latency claim. |
| `jam`, peak MiB | 186.7 / 186.9 / 187.1 | 143.3 / 143.3 / 143.5 | 7/7 | −23.3% |
| `jam --held`, ms | 1066 / 1422 / 1555 | 742 / 828 / 863 | 7/7 | −41.8% |
| `jam --held`, peak MiB | 227.6 / 227.8 / 228.0 | 162.1 / 162.2 / 162.3 | 7/7 | −28.8% |
| `jam-fresh`, ms | 1501 / 1714 / 2193 | 849 / 932 / 1403 | 6/7 | −45.62% |
| `jam-fresh`, peak MiB | 205.2 / 205.2 / 205.4 | 150.8 / 150.8 / 151.2 | 7/7 | −26.51% |

All three saved-take digests matched between revisions. The
tradeoff is a bins × neighbours matrix and more small FFT calls. The pitch
path still depends on the preceding frame. Further changes to the recurrence
risk different tie decisions. The tests compare the new path to an exhaustive
reference and check blocked vs whole-array YIN, including the last partial block.
No sound-quality judgement was made.

## Mastering an existing mix

`python scripts/measure_workflows.py release` reads the external stereo mix,
prepares both WAV masters, validates both files and moves them into the
disposable release folder. No FL render, MP3 or stems are included. Each run
compares the complete WAV bytes and check reports, excluding temporary paths.
The oversampling factor, filters, overlaps, original sample peaks and ceilings
stay the same. The change uses contiguous per-channel buffers and takes maxima
across phases in place. The cost is a temporary transpose per block and a small
loop per channel. Separate tests check mono, stereo and six channels against
unchunked oversampling, including isolated samples and chunk seams.

| Input | Before Q1 / median / Q3 ms | After Q1 / median / Q3 ms | Lower | Peak MiB medians |
|---|---|---|---|---|
| 16 s, 44.1 kHz | 2096 / 2429 / 2537 | 1345 / 1368 / 1591 | 6/7 | 179.4 → 177.2 |
| 24 s, 48 kHz (`--held`) | 2780 / 2945 / 3419 | 2248 / 2324 / 2396 | 7/7 | 205.9 → 204.7 |

The held-out reduction was 21.09%, smaller than 43.69% on the shorter input.
The rerun profile put more time in checking the written files than in limiting.
Skipping that pass would lose a check on the actual deliverables. Reusing the
first oversampled peaks across ceilings would retain more data and save only
one of four passes here. I stopped before changing the filtering or validation.

## Run details

The individual comparisons used `--base b5b31c7 --head 960fc7d` for live reads,
`--base b5b31c7 --head 015488f` for the first ping, search and `jam-fresh` checks, `--base 779b0e6 --head a8216ce` for Jam and
`--base a8216ce --head 696e997` for mastering. Search runs entirely
outside the Jam path. Ping and search were rerun against `b5b31c7` after each review.
The default commands compare the entire PR to main. Run the current driver for all comparisons.
Repeated under varying system load without changing other processes.

Python 3.12.10 x64, MCP 2.3.0, NumPy 2.4.4, SciPy 1.17.1 and SoundFile
0.13.1 on Windows. The bridge and piano-roll scripts were checked against
the repository. `python scripts/live_check.py --write` first passed 161 checks
with plugin-channel checks inapplicable on the stock sampler template. After
loading 3x Osc in the same disposable project, all 169 checks passed.
One idle connection probe timed out under load. Doctor succeeded on the
next probe. The change does not address intermittent idle wake timeouts.

<details>
<summary>Paired observations (before / after)</summary>

The old version ran first in odd pairs, second in even pairs. Jam path is the
intermediate search-only optimization. Jam final includes bounded FFTs.

| Case and unit | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Live main input ms | 1516.851 / 134.09 | 1405.352 / 152.627 | 1705.387 / 127.006 | 1504.01 / 131.074 | 1809.934 / 173.553 | 2671.211 / 197.712 | 3317.824 / 253.189 |
| Live held ms | 965.554 / 129.416 | 937.97 / 174.213 | 974.663 / 132.14 | 1467.956 / 128.282 | 1377.352 / 142.608 | 1123.788 / 146.142 | 936.397 / 139.006 |
| Jam path main input ms | 897.817 / 838.559 | 826.94 / 1415.62 | 992.438 / 400.766 | 697.485 / 1463.488 | 975.229 / 690.647 | 733.343 / 1255.28 | 795.099 / 550.721 |
| Jam path main input MiB | 192.1 / 186.6 | 186.8 / 186.7 | 186.5 / 187.0 | 186.9 / 186.4 | 186.6 / 187.2 | 186.6 / 186.8 | 186.7 / 186.6 |
| Jam path held ms | 1055.48 / 851.534 | 1922.33 / 1108.591 | 1681.869 / 798.371 | 1522.37 / 757.217 | 1793.348 / 943.913 | 1550.294 / 2231.198 | 1248.993 / 852.835 |
| Jam path held MiB | 234.2 / 227.6 | 227.6 / 227.5 | 227.8 / 227.4 | 227.9 / 227.7 | 227.8 / 227.8 | 227.8 / 227.5 | 227.8 / 227.5 |
| Jam final main input ms | 1232.201 / 508.8 | 766.148 / 396.901 | 1412.097 / 472.121 | 711.635 / 747.358 | 1185.755 / 351.875 | 2362.86 / 495.354 | 650.285 / 652.723 |
| Jam final main input MiB | 192.6 / 143.2 | 186.8 / 143.3 | 186.6 / 143.4 | 187.1 / 143.3 | 186.9 / 143.6 | 186.5 / 143.5 | 187.0 / 142.7 |
| Jam final held ms | 1421.695 / 828.133 | 1764.694 / 853.444 | 1677.995 / 672.816 | 1431.532 / 1031.969 | 1144.565 / 778.414 | 935.764 / 706.064 | 986.831 / 872.461 |
| Jam final held MiB | 234.0 / 162.0 | 227.6 / 162.2 | 227.9 / 162.4 | 227.8 / 162.1 | 227.6 / 162.3 | 227.6 / 162.1 | 228.0 / 162.3 |
| Jam fresh ms | 1442.792 / 800.318 | 924.386 / 898.489 | 1558.647 / 714.755 | 1780.852 / 932.131 | 1714.052 / 1795.065 | 3566.019 / 1011.829 | 2604.28 / 1873.174 |
| Jam fresh MiB | 211.1 / 150.8 | 205.2 / 151.2 | 205.2 / 150.8 | 205.5 / 150.7 | 205.1 / 151.2 | 205.1 / 151.2 | 205.3 / 150.7 |
| Release main input ms | 2321.816 / 1541.326 | 2428.669 / 1641.422 | 2581.203 / 1363.714 | 1869.234 / 1367.527 | 2597.928 / 1325.867 | 2493.603 / 2501.984 | 1758.444 / 1193.696 |
| Release held ms | 2809.216 / 2215.474 | 3630.438 / 2450.21 | 2944.833 / 2342.7 | 2751.485 / 2280.237 | 2603.889 / 2134.853 | 3362.633 / 2639.989 | 3475.469 / 2323.878 |

</details>
