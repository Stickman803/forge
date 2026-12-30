# Architecture

## From model to plan

`model_ir.py` turns a model description into a list of layer kinds and typed operators. An operator knows its shapes, its number format and how many bytes it reads a pass. Input can be a Hugging Face `config.json`, the header of a GGUF file or a saved spec from `specs/`. Unknown layer types are refused, not guessed.

`planner.py` prices those operators with `hw_profile.json`: memory bandwidth and integer rate of each card, launch costs, link speeds, swap costs by size and usable memory. It then searches for

- how many feed-forward rows, attention heads and output-head rows each card takes,
- how prompts are read: split inside the layer, or in stages of whole layers,
- which experts live in VRAM, which in RAM and which on disk,
- whether a swap should go straight to the other card or through host memory.

`python planner.py NAME --json plan.json` writes the plan. `--validate` replays the passes in `measured.json` and prints how far the model was off.

`core/codegen.py` turns a plan and an IR into the kernel slices of a dense or a Qwen4 layer. `core/gen_rdna2_gemm_i4.py` generates `core/ops/rdna2_gemm_i4.cuh`, the fully unrolled INT4 products. The complete backends in `exec/` use the same building blocks, but are written by hand around the split a plan suggested.

## Splitting inside a layer

For Glimmer the two RX 6700 XTs each hold half of the residual's columns and half of every matrix's rows. A card multiplies the half of the activations it already has while the other half arrives, then takes the other card's sums. The RX 6600 gets a thin slice of the feed-forward rows and of the output head, reads its activations from host memory and returns INT8 sums with a scale for every 64. Giving it a larger slice made the pass slower, because then it finishes last.

The drafter is cut the same way over the same three cards.

## Resident step programs

Launching a kernel costs microseconds and a layer has many phases, so one launch runs a whole pass. `core/steps.cuh` is the scheduler inside the kernel. Work-groups claim parts of the main steps, some of them in order, and take side steps while they wait for the other card. The first failure is recorded with a compare-and-swap, every wait has a deadline, and nothing depends on more than one group being resident: Windows may start only part of a launch.

`core/program.cuh` and the backends build the step tables on the host; `core/launch.cuh` holds the launch glue.

## Card-to-card transport

- `core/transport.cuh`: one `PeerChannel` between two cards. Each card writes into the other's memory and reads only its own. Small payloads go as 16-byte cells whose fourth word is a hash of tag, position and payload, so an old or torn cell cannot pass as new. Larger ones go as raw words with a flag per group.
- `core/tp_collectives.cuh`: sums, trades, broadcasts and expert rows on top of that. Swaps under 16 KB take host memory even when a direct path exists; `FORGE_TP_P2P_MIN_BYTES` moves the edge and `FORGE_NO_P2P=1` turns the direct path off.
- `exec/relay.hpp`: hands recurrent state and new keys from card to card when two cards take turns on prompt chunks.

A failed hand-off marks a ledger on its card, and only a verdict that has read both ledgers may accept a pass.

## Memory

- `mem/expert_pool.hpp`, `mem/placement.hpp`, `mem/expert_moves.hpp`: experts live on a card or in RAM and change places in the background, hottest for coldest, while passes go on.
- `mem/store.hpp`, `mem/tier_stream.hpp`: the same for models that do not fit in RAM, with storage as a third tier. Tested on the CPU with synthetic data.
- `mem/vram_slab.hpp`, `core/card_room.hpp`: allocation in blocks of at most 128 MiB, checked against what Windows says is really on the card. [kernels.md](kernels.md) says why.
- `mem/paced_loader.hpp`: loads packs without starving other programs of the disk.

## Engine and server

`exec/forge_engine.cpp` is a process that owns chats, sampling, tree speculative decoding and the prefix cache, and drives a backend DLL through the C ABI in `exec/forge_engine_hip_abi.h`. `exec/server.py` puts an OpenAI-style HTTP API in front of it: chat templates, streaming, tool calls, reasoning effort, image input and a restart when the engine reports a stuck card.

`sched/scheduler.py` and `sched/prefix_cache.py` are the readable Python versions of `scheduler.hpp` and `prefix_cache.hpp`. The tests run both and compare their traces.

## How it is checked

- **On the CPU.** `core/ops/check/lanes/hip/hip_runtime.h` stands in for HIP and runs a wave as 32 lanes on the processor, so kernels can be compared with float64 reference math without a card.
- **In the compiled code.** `args_check.py` and `isa_check.py` read the assembly: no register spills, every buffer passed as a named argument, no flat memory instructions. `peer_check.py` follows every load in the LLVM IR back to its arguments and fails if one could read the other card's memory.
- **Against a reference.** `reference/glimmer_ref.py` runs Glimmer in float32 PyTorch, `bench/golden.py` holds small float oracles, and the `score` commands of the bench scripts compute KL and first-choice agreement. These need the weights.
