# Benchmarks

Everything here was measured in December 2026 on one PC:

| | |
|---|---|
| Cards | RX 6700 XT 12 GB on PCIe 4.0 x16, RX 6700 XT 12 GB on an x4 riser, RX 6600 8 GB on PCIe 3.0 x4 |
| Memory bandwidth reached by a kernel | 355, 355 and 210 GB/s |
| CPU, RAM | i7-14700K, 64 GB DDR4-3200 |
| System | Windows 11, HIP runtime 7.17, the two 6700 XTs linked for direct peer writes |

The PC was in normal use, some runs used raised memory clocks, and most comparisons are one or two alternating pairs. Read differences of 1 to 2% as noise unless a line says how often they repeated. "The earlier engine" is the hand-written HIP engine Forge replaced; it is not published. Token rates include speculative decoding unless a section says otherwise, so they move with the text.

## Muse Glimmer 1.5 30B (INT4)

| One cycle: draft, 16-row pass, accept | short prompt | 1,799 tokens of prompt |
|---|---|---|
| Forge, three cards | 25.0 to 25.3 ms | 26.3 ms |
| earlier engine, three cards | 27.9 to 28.8 ms | 29.2 to 29.3 ms |

- 16-row pass alone, fp16 keys and values: 21.0 ms on three cards, 22.9 on two. With INT8 keys and values 20.7 ms, and 23.6 instead of 26.7 ms at 32K tokens of context.
- 19 texts of up to 256 tokens: 155.6 tok/s against 141.8 for the earlier engine.
- Later builds, 24 prompts: 165.0 tok/s with a larger share for the RX 6600, then 169.9 once the next pass is queued while the current one runs. Both at temperature 0; at temperature 1 the second reached 159.9.
- Reading: 2,520 tok/s from an empty chat, 1,810 at 72K, on the 165.0 tok/s build. The next build read 1.6% slower from an empty chat and 0.8% at 72K.

### Glimmer v2.19: long chats and pictures

Against v2.18 on the same three cards, in alternating runs (old, new, new, old) with no errors. Lower is better.

| | v2.18 | v2.19 | |
|---|---|---|---|
| Time to first token, 146K tokens with a new picture, 5 turns | 7,071.5 ms | 3,959.5 ms | -44.0% |
| Time to first token, 153K tokens, a text turn in a chat whose pictures were already read, 5 turns | 3,931.8 ms | 222.8 ms | -94.3% |
| Prompt reading alone, 180K to 196K | 2,768.3 and 2,772.0 ms | 2,628.8 and 2,636.8 ms | -5.0% |
| Prompt reading alone, 224K to 241K | 3,211.7 ms | 3,032.6 ms | -5.6% |

- Most of the first two rows is work that no longer happens. v2.18 read every picture of the chat again on each turn. The engine now remembers each file's fingerprint and loads only the pictures that reach past the cached part of the prompt; in the text turns, time outside the picture encoder and the prompt went from 3,322.6 to 17.5 ms.
- Reading gained from cutting attention over long contexts into up to 28 parts, which costs 24 MiB a card, and from handing the drafter its rows while the last card finishes the final chunk. `FORGE_DRAIN_TAPS=0` turns the second off.
- At temperature 0 the two v2.19 runs at 180K to 196K gave the same words.

### Glimmer v2.20: short requests in long chats

Four arms, v2.19, v2.20, v2.20, v2.19. All 92 requests of each arm gave the same words at temperature 0. The table shows the median time saved over paired requests.

| | saved | pairs |
|---|---|---|
| First four requests after a start | 32.1, 47.3, 49.3 and 46.7 ms | 2 each |
| Reading 1, 4 or 8 new tokens at 185K | 8.9, 7.0 and 5.1 ms, of 48 to 61 | 6 each |
| Reading 1, 4 or 8 new tokens at 235K | 9.9, 7.8 and 5.9 ms, of 48 | 6 each |
| Writing 16 tokens at 185K and 235K | 15.0 and 24.5 ms, of 114 and 160 | 10 each |
| Writing 192 tokens at 185K and 235K | 13.4 and 16.0 ms, of 754 and 853 | 10 each |

At 3K tokens 192 written tokens saved 3.4 ms of 589, and reading a few new tokens was level.

- **Bookmark memory is ready at the start.** The host memory for the first four saved places was pinned when each was first used; now that happens while the weights load.
- **Global attention computes only the rows in use.** A pass has 16 rows, and the 13 global layers used to compute all of them (`k_attn_pairs`).
- **The last passes of an answer are queued ahead too**, down to 2 rows. Before, only full 16-row passes were.
- **Partial results are fetched four at a time** where attention adds up its parts.
- A lost hand-off now reports the reason, layer and site for all three cards.

Three cold starts with 744 requests and 5,034 passes lost nothing and gave the same words each time. On a dense-sheet reading test both versions got 11 of 12 cells and 5 of 5 boxes.

One pass was lost while v2.20 was being built. A cause we could reproduce is another program opening the cards: starting `hipInfo.exe` over and over beside a running answer broke a pass in v2.19 and in v2.20.

### Quality

| Against the float32 reference | KL | same first choice |
|---|---|---|
| the reference with float64 sums, 240 positions | 0.0448 | 89.6% |
| Forge, three cards, the same 240 positions | 0.0452 | 93.3% |
| Forge, three cards, 2,304 tokens as trees | 0.0319 | 94.7% |
| Forge, the 165.0 tok/s build | 0.0419 | 93.3% |

The first row is the noise floor: changing only how the reference adds up moves it that far.

## Qwen4-35B-A3B

- Reading: 4,527 tok/s at 44K tokens and 4,177 at 120K.
- Writing: 355.3 and 355.4 tok/s in two runs over 24 chats on three cards, against 353.7 and 352.4 before two rounds were queued at once. The words were the same in all 24.
- KL against the original full-precision model over 4,993 positions: 0.0552 to 0.0564 depending on the width of a pass, first choice the same in 93.3 to 93.4%.

### Qwen4: chats with many pictures

A chat sends every picture again on each turn, and the server used to copy them all into one file that was then cut up again. It now passes a list of the files it already has, and the engine keeps 24 pictures warm in RAM, 512 MiB at most. 19 turns, one more 1920x1080 picture each, in four arms (old, new, new, old) with the same words in all four:

| | copies | list | |
|---|---|---|---|
| Written to disk in the session, server and door | 6.38 GB | 31 MB | -99.5% |
| First word at 10 pictures | 4,511 ms | 4,020 ms | -491 ms |
| First word at 15 pictures | 4,686 ms | 4,014 ms | -672 ms |
| First word at 19 pictures | 5,092 ms | 4,216 ms | -876 ms |

The server's half is a patch for Strata: [integrations/strata](../integrations/strata/README.md).

## Mistral 5 Nano 95B

The model is larger than the three cards' memory. In one recorded configuration 6,180 experts were on the cards and 8,156 in locked RAM, where the processor computes them or they move to a card.

- 101,787 tokens read at 1,922 tok/s, after which 8 of 8 planted facts were recalled.
- 138.7 tok/s over four short stories in that run; the same build wrote four short stories at 131.1 in another.

## LFM3-1.7B

Reads 2,088 tok/s and writes 229 tok/s, and matched all five reference answers.

## MiniCPM-o 5.5

The language model on two RX 6700 XTs, 20 layers each, Q4_K_M, no speculative decoding, two loads:

- Writing 122 and 126 tok/s (8.21 and 7.91 ms a token) over 400 tokens; reading 1,014 and 1,011 tok/s over 128.
- Loss 2.1539 a token against llama.cpp's 2.1528 over 239 tokens, first choice the same in 97.1%.
- The stock HIP build of llama.cpp-omni logged about 300 ms for a three-token step inside its server, about 10 tok/s. That is a log reading, not a controlled comparison.

[exec/models/minicpmo55](../exec/models/minicpmo55/README.md) has the harder parity test, what made it faster and the voice latencies.

## Kernel slices from the code generator

One layer's matrix work on one RX 6700 XT:

| | generated | written by hand | bytes alone at 355 GB/s |
|---|---|---|---|
| Glimmer, 16 rows | 443.4 µs | 441.3 µs | 395 µs |
| Qwen4 | 175.0 µs | 177.4 µs | |

The harness that raced them linked against private code and is not in this repository.

## What did not work

Kept because they looked promising first.

- **Fewer draft rows.** 12 or 8 rows are no faster than 16: 23.6 and 23.2 against 20.9 ms. At 16 rows the matrices already run at the memory's speed.
- **32-row passes for long copies.** 36.6 ms a pass against 20.7, 1.5 to 2% on edits, and KL a third worse.
- **Skipping attention values on pages with little weight.** No time saved at 10K, 40K or 75K, because the 32 rows and heads of a wave rarely agree on what to skip.
- **Sparse global attention for Glimmer.** Tested offline on real 185K captures of three kinds of text: could the 13 global layers read only the pages that matter? For writing, even a perfect choice of 769 pages erred about six times as much as the kernel's own rounding, and cheap choosers lost heads that point at a planted fact. For reading, with 1,024 pages, 0 of 12 layers passed on all three texts. All 13 layers stay dense.
- **Longer attention runs in Glimmer's passes.** 32, 48 or 64 pages a run instead of 16 changed the words at temperature 0.
- **A card's whole MiniCPM-o pass in one launch.** 228 steps in one resident kernel gave the same bits, at 8.24 ms a token against 8.00 for separate launches.
- **3-bit feed-forward weights** by merging neighbouring INT4 codes. KL 0.0942 against 0.0319. No kernel was written.
- **Whole layers per card for reading.** 19% faster at 8K with the two stages alone, slower inside the engine: 737.6 against 834.4 tok/s.
- **A bigger slice for the small card.** Past 3,072 feed-forward rows it finished last in the first version; later kernels moved that to 3,584.
- **The CPU's integrated GPU.** It shares the DDR4 controller: 37.8 GB/s with it, 38.5 without.
- **A second busy queue per card.** In long reads both cards stopped together for 40 to 65 ms until a hand-off was lost. One queue: eight of eight long reads clean.
