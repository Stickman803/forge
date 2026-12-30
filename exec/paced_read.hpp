#pragma once
#include "../mem/paced_loader.hpp"

namespace forge {

inline bool reads_paced() { return PacedPool::shared().paced(); }

inline int paced_read(int file, void* to, size_t bytes, size_t unpaced = PacedPool::UNPACED_BYTES, Priority lane = Priority::Bulk) {
    return paced_fd_read(file, to, reads_paced() ? bytes : std::min(bytes, unpaced), lane);
}

}
