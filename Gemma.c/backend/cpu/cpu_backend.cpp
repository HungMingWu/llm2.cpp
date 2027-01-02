module;
#include <cstdint>
module cpu_backend;

cpu_backend::cpu_backend(std::uint32_t count) : pool(count), scheduler(pool.get_scheduler()) {}
