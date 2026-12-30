# MiniCPM-o 5.5 on two RX 6700 XTs

The language model of MiniCPM-o 5.5 (GGUF architecture `qwen35moe`: 40 layers, 256 experts with 8 used, linear attention in three layers of four) as a DLL with a small C ABI, `forge_minicpmo55_abi.h`. Each card holds 20 layers. A patch puts it behind `llama_decode`, so [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) can hold live voice conversations with it: see [HOOK.md](HOOK.md).

## Results

RX 6700 XTs on PCI buses 3 and 6, December 2026, Q4_K_M weights, no speculative decoding.

| | first load | second load |
|---|---|---|
| Writing, 400 tokens in an empty 2,048 context | 8.21 ms a token, 122 tok/s | 7.91 ms, 126 tok/s |
| Reading, 128 tokens | 1,014 tok/s | 1,011 tok/s |

In the server logs of a voice conversation, the stock HIP build of llama.cpp-omni took about 300 ms for a step of three tokens, about 10 tok/s. That is a log reading from inside the server and not a controlled comparison: its card assignment was not the best one (see below).

**Quality.** On 239 tokens of prose, code and facts at 16,384 context, the loss was 2.1539 a token against llama.cpp's 2.1528, and the most likely token was the same in 97.1% of places. In a harder test of 40 rows, with embeddings on an M-RoPE grid and removed and shifted ranges, the first choice matched llama.cpp in 30 of 40; a differing one was at most 0.86 logits behind, and the highest KL was 0.142.

Part of that gap is the model's own sensitivity. Nudging its input by one part in ten million moves the final logits to a cosine of 0.990. An engine with exact float activations matched llama.cpp in 34 of the 40, and Forge on the CPU emulator in 33.

Saving the state, decoding, loading it and decoding again gave the same bits.

**Compiled code.** 39 kernels for `gfx1031` and `gfx1032`: no scratch memory, no flat memory instructions, no buffer hidden inside a struct or a number.

## What made it faster

- **Keeping the cards awake: 13.95 to 8.00 ms a token.** The cards take turns, and an idle one drops its clocks. The same 20 layers took 3.45 ms straight after a pass, 6.29 after 8 ms of rest and 10.28 after 40. The second card's pass is now queued at once behind a one-wave gate, and another one-wave kernel holds each card for at most 100 ms after a pass.
- **Matrix rows in tiles: 199 to 936 tok/s reading.** A wave loads its activations once and streams 16 matrix rows past them, 8 at width 4,096.
- **One int8 scale for 64 activation values.** With one scale per vector a single outlier rounded the rest away, and the first layer's linear attention matched llama.cpp at a cosine of only 0.98.

## What did not work

- **A card's whole pass in one launch.** 228 steps in one resident kernel gave the same bits and no speed: 8.24 against 8.00 ms a token with the gates, and 8.32 to 8.61 with other team counts.
- **Voice models on a card Forge had filled.** `ROCm0` turned out to be a 6700 XT, because HIP on Windows ignores the order in `HIP_VISIBLE_DEVICES`. 4.7 GB spilled into system memory. Medians of the same conversation:

| | on the shared 6700 XT | on the RX 6600 |
|---|---|---|
| Token2Wav, a second of audio | 1,552 ms | 308 ms |
| talker, a unit | 1,577 ms | 266 ms |
| Whisper, a unit | 81 ms | 46 ms |

Still open: the first spoken unit of one conversation took 1,553 ms because the talker's first turn took 1,620. In five other runs that turn took 255 to 422 ms.

## Build and pack

Set `FORGE_ROCM` first; the main README lists the other variables.

```bat
exec\models\minicpmo55\build_minicpmo55.bat
python exec\models\minicpmo55\pack_minicpmo55.py --gguf MiniCPM-o-5_5-Q4_K_M.gguf --out minicpmo55.pack
```

`build_minicpmo55.bat WHAT OUT` builds one part: `cells`, `dll`, `obj`, `gfx1031`, `gfx1032`, `check`, `lanes`, `layers`, `cardlayers`, `bench`, `ref` or `parity`. No build step touches a card. `ref` is skipped unless `LLAMA_OMNI_DIR` names a llama.cpp-omni checkout; `LLAMA_OMNI_LIBS` names its static CPU build, by default `build-ref` inside it:

```bat
cmake -S %LLAMA_OMNI_DIR% -B %LLAMA_OMNI_DIR%\build-ref -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DGGML_NATIVE=ON
cmake --build %LLAMA_OMNI_DIR%\build-ref --target llama
```

The pack is 19.70 GiB, 19.43 of it for the cards. Packing is lossless: each Q6_K row is laid out anew, turned back and compared byte for byte.

## Check it

| Program | What it does | Card |
|---|---|---|
| `test_cells.exe` | 300 random games of add, remove, shift and compact against a plain model of the cache | no |
| `forge_minicpmo55_lanes.dll` | the same engine on the CPU emulator, takes the place of the real DLL | no |
| `ref_minicpmo55.exe model.gguf seen.bin out.bin [N \| trace \| twice]` | writes llama.cpp's answers; `seen.bin` holds 16 float32 embeddings of width 2,048 | no |
| `parity_minicpmo55.exe engine.dll minicpmo55.pack out.bin [ctx] [tokens]` | compares an engine with those answers; `tokens` adds the speed test | with the real DLL |
| `test_layers.exe`, `test_card_layers.exe` | one layer at a time against a trace | the second |
| `bench_minicpmo55.exe minicpmo55.pack seen.bin\|- [ctx]` | time by kernel, sensitivity to nudged input | yes |
