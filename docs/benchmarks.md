# Benchmarks

Everything here was measured in December 2026 on one PC:

| | |
|---|---|
| Cards | RX 6700 XT 12 GB on PCIe 4.0 x16, RX 6700 XT 12 GB on an x4 riser, RX 6600 8 GB on PCIe 3.0 x4 |
| Memory bandwidth reached by a kernel | 355, 355 and 210 GB/s |
| CPU, RAM | i7-14700K, 64 GB DDR4-3200 |
| System | Windows 11, HIP runtime 7.17, the two 6700 XTs linked for direct peer writes |

The PC was in normal use, some runs used raised memory clocks, and most comparisons are one or two alternating pairs. Read differences of 1 to 2% as noise unless a line says how often they repeated. "The earlier engine" is the hand-written HIP engine Forge replaced; it is not published. Token rates include speculative decoding, so they move with the text.

## Muse Glimmer 1.5 30B (INT4)

| One cycle: draft, 16-row pass, accept | short prompt | 1,799 tokens of prompt |
|---|---|---|
| Forge, three cards | 25.0 to 25.3 ms | 26.3 ms |
| earlier engine, three cards | 27.9 to 28.8 ms | 29.2 to 29.3 ms |

- 16-row pass alone, fp16 keys and values: 21.0 ms on three cards, 22.9 on two. With INT8 keys and values 20.7 ms, and 23.6 instead of 26.7 ms at 32K tokens of context.
- 19 texts of up to 256 tokens: 155.6 tok/s against 141.8 for the earlier engine.
- Later builds, 24 prompts: 165.0 tok/s with a larger share for the RX 6600, then 169.9 once the next pass is queued while the current one runs. Both at temperature 0; at temperature 1 the second reached 159.9.
- Reading: 2,520 tok/s from an empty chat, 1,810 at 72K, on the 165.0 tok/s build. The next build read 1.6% slower from an empty chat and 0.8% at 72K.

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

## Mistral 5 Nano 95B

The model is larger than the three cards' memory. In one recorded configuration 6,180 experts were on the cards and 8,156 in locked RAM, where the processor computes them or they move to a card.

- 101,787 tokens read at 1,922 tok/s, after which 8 of 8 planted facts were recalled.
- 138.7 tok/s over four short stories in that run; the same build wrote four short stories at 131.1 in another.

## LFM3-1.7B

Reads 2,088 tok/s and writes 229 tok/s, and matched all five reference answers.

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
- **3-bit feed-forward weights** by merging neighbouring INT4 codes. KL 0.0942 against 0.0319. No kernel was written.
- **Whole layers per card for reading.** 19% faster at 8K with the two stages alone, slower inside the engine: 737.6 against 834.4 tok/s.
- **A bigger slice for the small card.** Past 3,072 feed-forward rows it finished last in the first version; later kernels moved that to 3,584.
- **The CPU's integrated GPU.** It shares the DDR4 controller: 37.8 GB/s with it, 38.5 without.
- **A second busy queue per card.** In long reads both cards stopped together for 40 to 65 ms until a hand-off was lost. One queue: eight of eight long reads clean.
