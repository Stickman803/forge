# Forge

An LLM inference engine for two or three consumer AMD RDNA 2 cards in one Windows PC. It takes a model description and a hardware profile, plans which card holds and computes what, generates or instantiates HIP kernels for that split, and serves the result behind an OpenAI-compatible API.

It was built for, tuned on and measured on one machine: 2x RX 6700 XT, 1x RX 6600, Windows 11. Read [Limits](#limits) before you expect it to run on yours.

## Why

Consumer cards of this generation have fast memory, little of it, and no fast link between them. On Windows it is harder still: WDDM decides where allocations land, the driver exposes no peer access to HIP, clocks drop while a card waits, and a 4 KB hand-off through system RAM takes about 7 µs when the cards have been busy with their own memory. Frameworks usually split by whole layers, which leaves one card idle while another works.

Forge splits inside the layer instead. Each big card holds half of the residual stream and half of every matrix, and multiplies while the other card's activations are still on the wire. That only pays if every hand-off is a few microseconds and every kernel runs near the memory's own speed, so most of this repository is about those two things.

## How it fits together

```
config.json / GGUF ──> Model IR ──> Planner <── hw_profile.json
                                       │
                                       v
                          Codegen + RDNA 2 HIP kernels
                                       │
                                       v
             split executor (resident kernels, card-to-card transport)
                                       │
                                       v
       scheduler, prefix cache, speculative decoding ──> OpenAI-style server
```

| Stage | What it does | Where |
|---|---|---|
| Model IR | Reads a `config.json`, a GGUF header or a saved spec into typed operators: attention, DeltaNet recurrence, MoE, norms, heads | `model_ir.py`, `specs/` |
| Planner | Prices each operator on each card and picks the cut of feed-forward rows, heads, output head and experts; places cold experts in RAM | `planner.py`, `hw_profile.json` |
| Codegen and kernels | INT4/INT8/FP6/FP8 matrix products, attention over INT8 KV pages, DeltaNet, MoE and norms, tuned for `gfx1031` and `gfx1032` | `core/`, `core/ops/` |
| Executor | Kernels that stay resident for a whole pass, tagged card-to-card swaps with bounded waits, prompt readers, model backends as DLLs behind a C ABI | `exec/` |
| Memory | Weight packs, expert placement and movement between VRAM, RAM and disk, allocation that survives WDDM | `mem/` |
| Serving | Several chats, chunked prefill, prefix cache, tree speculative decoding with a drafter, tool calls and images | `sched/`, `exec/forge_engine.cpp`, `exec/server.py` |

More detail: [docs/architecture.md](docs/architecture.md).

## Measured results

All on the machine above (i7-14700K, 64 GB DDR4-3200; the cards sit at PCIe 4.0 x16, x4 behind a riser, and 3.0 x4). Speeds are wall-clock with speculative decoding on unless a row says otherwise, so they depend on the text. [docs/benchmarks.md](docs/benchmarks.md) has the conditions, the comparisons and the experiments that lost.

| Model | Cards | Writing | Reading |
|---|---|---|---|
| Muse Glimmer 1.5 30B, INT4 | 3 | 169.9 tok/s, mean of 24 prompts at temperature 0 | 2,520 tok/s from an empty chat, 1,810 at 72K |
| Qwen4-35B-A3B | 3 | 355 tok/s, mean of 24 chats | 4,527 tok/s at 44K, 4,177 at 120K |
| Mistral 5 Nano 95B, most experts in system RAM | 3 | 138.7 tok/s over four short stories | 1,922 tok/s over 101,787 tokens |
| LFM3-1.7B | 1 | 229 tok/s | 2,088 tok/s |
| MiniCPM-o 5.5, language model, no speculative decoding | 2 | 122 to 126 tok/s | 1,011 to 1,014 tok/s |

The rows come from different builds and days; each is the figure of one recorded run. The Glimmer reading figures are from the version before the writing figure, which read 1.6% slower from an empty chat.

Glimmer v2.19 mostly shortens long chats with pictures. Against v2.18 in alternating runs, time to first token fell from 7,071.5 to 3,959.5 ms for a new picture at 146K tokens (-44.0%) and from 3,931.8 to 222.8 ms for a text turn at 153K with its pictures already read (-94.3%). Reading the prompt took 5.0 to 5.6% less time from 180K to 241K.

Glimmer v2.20 shortens small requests in long chats: 16 tokens at 235K tokens of context take 24.5 ms less than in v2.19, at 185K 15.0 ms less, with the same words in all 92 paired requests.

Qwen4 chats with many pictures now pass a list of files instead of copies: 31 MB written to disk over 19 turns instead of 6.38 GB, and the first word at 19 pictures after 4,216 instead of 5,092 ms. Strata's server can do the same with [a small patch](integrations/strata/README.md).

MiniCPM-o 5.5 runs behind `llama_decode` in llama.cpp-omni, so the omni server holds live voice conversations with it: [exec/models/minicpmo55](exec/models/minicpmo55/README.md).

Against the hand-written engine Forge replaced, in the same session on the same three cards: one Glimmer cycle of drafting, a 16-row pass and acceptance took 25.0 to 25.3 ms against 27.9 to 28.8, and 19 texts averaged 155.6 against 141.8 tok/s. Nobody has benchmarked Forge against llama.cpp or vLLM under controlled conditions, so this repository makes no claim about that.

Quality was scored as KL divergence from a reference: 0.032 to 0.042 for Glimmer depending on the build, where two summing orders of the reference itself already differ by 0.045 on a 240-position sample, and 0.055 to 0.056 for Qwen4 against the original full-precision weights.

### Card to card on Windows

AMD's Windows driver allows a 6700 XT to write into the other one's memory but not to read it. HIP asks for both and so reports no peers. With the cards linked and a private copy of the runtime that accepts write-only peers, HIP kernels on Windows can write straight into the other card:

| 1 MB swap, both ways at once | RAM idle | RAM under a 37 GB/s CPU load |
|---|---|---|
| through host memory | 265 µs | 754 to 942 µs |
| direct | 253 µs | 257 µs |

Swaps under about 16 KB are still quicker through host memory, and there one early write to RAM saves 4 µs of a 7 µs swap. [docs/p2p-wddm.md](docs/p2p-wddm.md) explains both, with the costs. The early write also has its own small library: [rdna2-win-tap](https://github.com/Stickman803/rdna2-win-tap).

## Try it without a GPU

The planner, the scheduler, the server and the tests run on the CPU. The tests compile C++ with the SDK's clang, so they need the toolchain below but no card.

```
pip install -r requirements.txt
python planner.py glimmer-1.5-30b --cards 3,6,12
python planner.py --validate
```

`--validate` replays 20 measured passes through the cost model. On this machine's data it lands within 8% on 9 of them, is up to 15% too slow on 32-row Glimmer passes and up to 37% too fast on Mistral passes with cold experts.

## Build

You need Windows 10 or 11, Visual Studio 2022 Build Tools (C++), Python 3.12 or later and a ROCm/HIP SDK for Windows that holds `lib\llvm\bin\clang++.exe`. Everything here was built with the `rocm_sdk_devel` 10.2 wheel from [TheRock](https://github.com/ROCm/TheRock).

```
set FORGE_ROCM=D:\rocm
exec\build_serve.bat
exec\build_hip_bridge.bat
python -m pytest
```

| Script | Builds |
|---|---|
| `exec\build_serve.bat` | the engine, the door for Strata's server and the CPU stand-in the server tests use; run it before pytest |
| `exec\build_hip_bridge.bat` | Glimmer on two cards, with its drafter |
| `exec\relay_check.bat serve3` | Glimmer split over three cards |
| `exec\relay_check.bat read3` | the same with the long-context reader and saved places |
| `exec\build_qwen4_dll.bat` | Qwen4 |
| `exec\build_mistral5_dll.bat` | Mistral 5 Nano; its drafter is `build_mistral5_drafter.bat` |
| `exec\build_lfm3_dll.bat` | LFM3 |
| `exec\models\minicpmo55\build_minicpmo55.bat` | MiniCPM-o 5.5, with its checks |
| `core\ops\compile_check.bat` | every shared kernel for both targets, with CPU checks against reference math |
| `p2p\build.bat` | the PCIe microbenchmarks; the Vulkan ones need `VULKAN_SDK` |

| Variable | Meaning | Default |
|---|---|---|
| `FORGE_ROCM` | HIP SDK root | `HIP_PATH`, `ROCM_PATH` |
| `FORGE_HOME` | build outputs, scratch files | `build\` |
| `FORGE_MODELS_DIR` | weights and packs | `models\` |
| `FORGE_HIP_BIN` | folder with the `amdhip64_7.dll` to load | `%FORGE_ROCM%\bin` |
| `FORGE_REF_DIR` | reference logits | `%FORGE_HOME%\ref` |
| `FORGE_VCVARS` | `vcvars64.bat`, when it is not in the Build Tools folder | |

[docs/building.md](docs/building.md) covers packing weights, starting the server and the tests that skip themselves.

## Directory map

```
model_ir.py, planner.py   model description and placement
specs/                    saved IR of eight models
hw_profile.json           measured rates of the machine; measured.json holds passes to validate against
core/                     codegen, step programs, transport, collectives, CPU expert kernels
core/ops/                 RDNA 2 kernels; check/ runs them on the CPU and audits the compiled ISA
exec/                     engine, server, split executors, model backends
exec/models/              qwen4, mistral5, lfm3, minicpmo55
integrations/             patches for other servers
mem/                      packs, expert pool, WDDM-aware allocation
sched/                    scheduler, KV and prefix cache
bench/                    roofline and kernel benchmarks, scoring against references
p2p/                      card-to-card research: link, runtime patch, latency benchmarks
reference/                float32 PyTorch reference for Glimmer
docs/                     how it works and what was measured
```

## Limits

- **Two chips, one layout.** Kernels target `gfx1031` and `gfx1032`. PCI bus numbers 3, 6 and 12 are written into `core/bus_select.hpp`, `hw_profile.json` and several backends. On another PC you will be editing those.
- **No weights here.** The backends read Forge's own packs, which you make from the original weights with the scripts in the repository. Those scripts know the exact checkpoints they were written for.
- **The planner proposes, the backends are written by hand.** Its splits guided the shipped ones, but only the kernel slices from `core/codegen.py` come straight from a plan. The larger specs (Intellect-4 284B, Mistral 5 Flash 422B, the generic 70B and 120B) have only been planned, never run.
- **Direct peer writes** need CrossFire linking and a patched copy of AMD's runtime. Everything works without them, through host memory.
- **Windows only.** Nothing was tried on Linux.

## Related

- [rdna2-win-tap](https://github.com/Stickman803/rdna2-win-tap): the early write that keeps the path to RAM awake, as a header with its benchmark.
- [Strata](https://github.com/Stickman803/Strata): a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), whose HIP work Forge's Qwen4 drafter and resident programs are derived from. See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## License

MIT, see [LICENSE](LICENSE).
