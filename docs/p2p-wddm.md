# Card to card under WDDM

Two RX 6700 XTs, one on PCIe 4.0 x16 and one behind an x4 riser, Windows 11, HIP runtime 7.17.26391, December 2026. The programs are in `p2p/`.

## Peer writes exist, peer reads do not

1. AMD's display library reports that the two 6700 XTs can be linked (`adlcf.py`). After linking and a restart, DirectX 12 shows one adapter with two nodes and cross-node tier 2.
2. A DirectX 12 copy that writes into the other card is correct both ways at 6.5 to 6.9 GB/s, the speed of the x4 slot. A copy that reads from the other card returned wrong data every time (`lda.cpp`).
3. HIP still reports no peers. Its runtime wants both peer read and peer write from the driver, and the driver grants only write.
4. `install_rt.py` makes a private copy of one exact runtime build with the read half of that test skipped: six bytes, plus the PE checksum. It checks the hash first, refuses any other build and leaves the installed runtime alone. With it, `peer.cpp` writes 64 MB each way with 0 wrong words.

The RX 6600 cannot be linked and gets no peers.

**What it costs.** DirectX then sees the pair as one card, which confuses programs that pick a GPU by adapter. Never read through a peer pointer, and never import a peer's DirectX memory into HIP on the wrong card: the call succeeds, but the kernel works on local memory.

**A trap.** HIP on Windows maps the other card's memory for a kernel only once a kernel has taken that pointer as a direct argument. Inside a struct it is not mapped, the write never arrives and no error is raised. After one kernel has taken it directly, structs work too. Forge writes a test word into every inbox at start.

## Direct against host memory

Both cards read their own memory hard for 30 µs, then swap. Best of the ways tried, every word checked, one early write in both cases (next section):

| each way | host memory | direct |
|---|---|---|
| 4 KB | 2.95 µs | 2.94 µs |
| 12 KB | 4.4 µs | 3.4 µs |
| 24 KB | 7.3 µs | 5.8 µs |
| 48 KB | 13.0 µs | 10.5 µs |
| 96 KB | 23.9 µs | 21.1 µs |
| 192 KB | 46.8 µs | 45.2 µs |
| 1 MB | 265 µs | 253 µs |

The difference opens up when the CPU keeps RAM busy, here with 37 GB/s of copying:

| each way | host memory | direct |
|---|---|---|
| 12 KB | 8.2 to 9.8 µs | 3.4 to 4.5 µs |
| 48 KB | 29.9 µs | 11.0 µs |
| 96 KB | 54 to 60 µs | 21.3 µs |
| 1 MB | 754 to 942 µs | 257 µs |

The source of the first table, a third version of `delay/lay2.cpp`, was not kept in this repository.

Inside Forge's collectives, which add tags and ledgers and run back to back without the early write, the picture at small sizes is different: 4 KB takes 4.75 µs through host memory and 10.22 direct, 16 KB 11.88 either way, 64 KB 61 against 22, 1 MB 1,229 against 275. So the collectives switch at 16 KB.

A lab gain is not an engine gain. Cutting the hand-off by 4 µs inside the Qwen engine was worth 0.3% at most, because it hid behind other work.

## The path to RAM falls asleep

If a card sends nothing towards RAM for 8 to 12 µs (about 5 on the RX 6600), its next access is about 4 µs late. One uncached 4-byte write to any pinned word, 4 to 10 µs before the hand-off, wakes it:

| swap through host memory | plain | with the early write |
|---|---|---|
| 6700 XT pair, 4 KB | 7.3 µs | 3.2 µs |
| 6700 XT pair, 12 KB | 8.7 µs | 4.3 µs |
| 6700 XT and 6600, 4 KB | 11.9 µs | 5.9 µs |
| 6700 XT and 6600, 12 KB | 13.7 µs | 8.9 µs |

The driver's link power-saving switches changed nothing, so what sleeps is probably inside the card. [rdna2-win-tap](https://github.com/Stickman803/rdna2-win-tap) packages this with its own benchmark.

## A waiting card slows down

- A kernel that only spins lets the memory clock fall from 2138 to 192 MHz. Latency measured on idle cards is therefore several times too high, and an early version of this study concluded from such numbers that direct writes were useless.
- A 6700 XT with nothing to do for 5 to 10 ms drops to about 500 MHz and stays there for the next 6 to 8 ms of work. The same expert products took 8 ms instead of 2.1. Launching the receiving kernel early and letting it read its own memory while it waits fixed that.

## Polling and ordering on RDNA 2

- A card that waits for a peer's write must poll with `glc slc dlc` loads. Every other load kept returning its own stale cache line.
- Data sent directly with its flag through RAM is unsafe: the flag overtakes the data. Send both the same way, or put the tag inside every 16 bytes.

## The programs

| File | What it does |
|---|---|
| `adlcf.py` | shows the CrossFire state; `on` and `off` change it, and a restart applies it |
| `dx12nodes.py`, `clq2.py`, `hipc.py DIR` | what DirectX 12, OpenCL and a HIP runtime report about peers |
| `lda.cpp`, `bridge.cpp` | DirectX 12 copies between nodes; importing that memory into HIP |
| `install_rt.py` | the private runtime, in `%FORGE_HOME%\rocm-p2p` |
| `peer.cpp`, `ping.cpp`, `ping2.cpp`, `exch.cpp` | correctness, round trips, swaps by size |
| `delay/lay.cpp`, `delay/lay2.cpp` | a swap between two stretches of work, with and without the early write |
| `delay/hop*.cpp`, `delay/keep.cpp`, `delay/awake.cpp`, `delay/push*.cpp`, `delay/cpuin*.cpp`, `delay/vkin2.cpp`, `delay/clin.cpp`, `delay/rambusy.cpp` | what wakes the path, and how fast the CPU can write into a card |

`p2p\build.bat` builds most of them. `cpuin2.cpp` and `clin.cpp` need the Vulkan and OpenCL headers and are not in the script. Cards are found by PCI bus: set `FORGE_HUB_BUS`, `FORGE_TWIN_BUS` and `FORGE_HELPER_BUS` if yours are not 3, 6 and 12. The Vulkan programs read their `.spv` from the current folder.

These programs drive the hardware directly. Linking cards and running a patched runtime are at your own risk.
