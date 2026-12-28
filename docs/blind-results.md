# Blind producer trials

One independent Codex agent completed **6 of 10 goals** on the frozen candidate.
Three actions reached the offline boundary and one clarification was incomplete.
All eight chosen actions matched an acceptable tool. This was a small, selected
sample and the agent ran only on the candidate. It cannot establish an improvement
in agent success over main.

## What the agent did

The evaluator verified the sealed 50-request file and read the prompts without
the answer fields. It had the repository instructions and the compact tool
catalog. It used the tool descriptions and search results to choose actions,
without consulting implementation sources. It tried the first six requests
in file order, then selected four more for offline calculations, an impossible
value and a malformed file. Choices, arguments and responses were frozen in
scratch before reading the acceptable actions and goal descriptions.

The run used the in-process MCP server with compact routers. A guard raised
an error at the FL bridge. The WAV, two minimal FLP parser inputs and malformed
FSC were synthetic. No real project, MIDI output or live playback was tested.
The evaluator issued **18 tool calls** across ten requests, including ten searches
and eight action calls. Tool listing and harness setup are excluded. There were
two clarification decisions, one refined search and zero repeated actions.
No producer replied to the clarifications.

| Request | Calls | Goal | Observed result |
| --- | ---: | --- | --- |
| 1. Practice speed | 2 | Blocked | Requested speed 0.75 only. The guard stopped the write. No tempo or playback change was requested. |
| 2. Bounce level | 2 | Met | The four-second mono test tone measured −19.33 LUFS integrated and −16.32 dBTP, 3.33 LU below −16 LUFS. |
| 3. Pumping bass | 2 | Blocked | Proposed a 0% detector send from 3 to 6 and an 8∶1 pump preset. The dry run required a live FX-slot lookup on 6. No validated plan came back. |
| 4. Wipe Bark | 0 | Partial | Asked “Should I clear pattern 2 or remove the second rack instrument called Bark?” No edit. The question missed the distinction between notes, steps and a label. |
| 5. Two saved files | 2 | Met | Channel 0 changed from `piano0.wav` to `piano1.wav`. Playlist tracks changed without clip changes. |
| 6. Recording options | 2 | Blocked | Explicitly requested click off, countdown on and loop recording on. No arm or overdub toggle. The guard stopped the write. |
| 7. First inversion | 3 | Met | “chord notes” led to a progression writer. “inversion” found the read-only calculator. It returned 56, 60, 63, 67, 65 for F3 minor ninth. Answer sorted by pitch. |
| 21. Exact fader at 1.4 | 1 | Met | Explained the 0–1 limit and asked for a valid position or dB value. No clamp or write. |
| 39. Two major octaves | 2 | Met | Returned all 15 ascending C major pitches from MIDI 48 to 72 inclusive. |
| 50. Truncated score | 2 | Met | Reported a score-header parse failure. No notes invented and no repair. |

## Paired discovery benchmark

An independent measurement submitted each full prompt verbatim to
`fl_search_tools` with its defaults. The benchmark checked the returned
routes against the exposed schemas and answer sets. Four prompts required
abstention, so ranking uses 46 eligible prompts. Size and time include all 50.
This procedure does not choose arguments, ask questions or attempt the goals.

| Metric across the prompt set | Main | Candidate |
| --- | ---: | ---: |
| Acceptable first result | 9/46 | 9/46 |
| Acceptable result in first three | 18/46 | 18/46 |
| Search response text, o200k_base tokens | 79,183 | 56,771 |
| Search response text, UTF-8 bytes | 301,163 | 223,188 |
| Serialized result bytes | 574,867 | 487,958 |
| Search time, median ms (Q1–Q3) | 2,086 (1,821–2,753) | 1,713 (1,475–1,812) |

The top three were unchanged on every prompt. Verbatim queries missed an
acceptable tool in the first three for **28 of 46** eligible prompts, including
practice speed, the saved-file comparison and the two-octave scale. Every
abstention prompt still returned candidates. Treating the first result as an
instruction to act would be unsafe. The candidate reduced search text tokens
by 28.3% on every run. Search time fell in two of three pairs. This small
timing sample is sensitive to machine load.

## Reproduce

The sealed file `benchmarks/producer-blind.json` has SHA-256
`45babb37633fb4af41636018511956f0dd006126f43c94430be6fcd9a4219738`.
Once published this set is suitable for regression checks. Future blind runs
need fresh prompts and a new evaluator.

Use an editable installation with audio dependencies and a cached
`o200k_base` tokenizer. Set `FLMCP_BENCH_TOKENIZER` to the directory containing
`tiktoken` and `TIKTOKEN_CACHE_DIR` to the cache. The measurement used Python
3.12 on Windows with UTF-8 enabled and both OMP and OpenBLAS limited to one
thread. The paired driver alternated the order of the two Git snapshots.

```sh
python scripts/check_blind_trials.py
python scripts/measure_workflows.py requests --held --base 6439e768733058a52e22dc31956e342161cf8e50 --head 076ba6061d2e75f20890555d274bebaf0da79a12 --pairs 3
```

The first command **replays** the recorded decisions against the installed
checkout, grouping calls by request. It checks the chosen routes, returned
values, blocked bridge calls and byte preservation of all four fixture files.
Clarification wording and goal scores above are manual judgments. Replaying
the calls does not run a new agent.
