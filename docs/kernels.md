# Kernel and memory notes for RDNA 2

What moved the numbers, measured on RX 6700 XT (`gfx1031`) and RX 6600 (`gfx1032`) under Windows. Times are for the Glimmer slice unless a line says otherwise.

## Matrix products

- **Unrolled loops and weights read ahead.** Each step issues the next weight load before it uses the line it holds. Reading two steps ahead spilled registers.
- **One `noinline` function per phase.** With everything inlined, the kernel's own scalars shared two register banks with the activation words and stalled the dot products eight times a step.
- **Waves in teams.** Single waves working on different parts evicted each other's activations from the 16 KB scalar cache. Groups of eight waves on neighbouring rows of one part took a layer from 595 to 458 µs.
- **Spread the spare groups.** First come, first served puts the claims on the nearest SIMDs. One spare group per shader array brought 744 down to 595 µs.
- **Scalar loads return out of order.** LLVM turns a wait on one into a wait on all. Loading two lines, waiting once and then asking for the next two keeps work over each wait.
- **Dot latency in attention.** Adding a token's score in two sums that take turns cut a global layer at 75K from 0.344 to 0.329 ms. Four sums were no better.

Together with the hand-overs between phases, this took the slice from 839 to 443 µs a layer.

## Memory under WDDM

- **A big `hipMalloc` can land in system RAM** although the card has room. On the RX 6600, 2,823 of 5,999 MiB did, in ten of ten fresh tries, and those experts ran about 40 times slower. Blocks of 128 MiB stayed on the card. `mem/vram_slab.hpp` allocates that way and measures each block's fill rate.
- **`hipMemGetInfo` reports free memory while Windows is pushing yours out.** `core/card_room.hpp` asks `D3DKMTQueryStatistics` instead and agreed with Windows' own counters within 2 MiB in 99% of samples on the cards.
- **Leave room.** With about 550 MiB still shown as free, Windows had already pushed out 128 MiB. Forge keeps 576 MiB back.
- **`hipFree` keeps small blocks** inside the process, up to an eighth of the card. `GPU_RESOURCE_CACHE_SIZE=64` limits that.

## Launches

- Windows may start only part of a launch while something else holds the card. If the groups that did start all wait for work nobody took, the launch hangs, so the groups that work in order must be the last of a launch, not the first.
- `hipStreamQuery` is not free: asking every 16 sums raised one sum from 9.1 to between 19.7 and 24.6 µs.
- A kernel that waits for another card needs its own deadline, well under the 2 s after which Windows resets the driver.
