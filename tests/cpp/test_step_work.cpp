/// The work of a step of the V3 kite, held to what it is so that it does not grow unseen: the
/// stages and kernel instances of a rate, the numbers it sets back and the places its kernels
/// add to, the products of its Jacobian and those of them taken one by one, and with
/// COUNTS_ALLOCATIONS the memory that a rate, a Jacobian and a step between two solves of the
/// wing's circulation ask for, which is none, and how often a step that solves does.
///
///     test_step_work <directory of the V3 kite> <its conditions, unzipped>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

#include "elimination.hpp"
#include "model.hpp"
#include "structure.hpp"
#include "wiring.hpp"

using namespace symawe;

namespace {

constexpr long MAX_STAGES = 47, MAX_INSTANCES = 459, MAX_RESET = 4209, MAX_TARGETS = 71;
constexpr long MAX_PRODUCTS = 118537, MAX_SINGLE = 36943, MAX_SOLVING = 118;
/// The V3 flies in a uniform wind with no point confined.
constexpr Resting RESTING = 1 << WIND_PROFILE | 1 << CONFINEMENT;
std::atomic<long> n_allocations = 0;
int n_failed = 0;

} // namespace

#ifdef COUNTS_ALLOCATIONS
extern "C" {
void *__real_malloc(size_t size);
void *__real_calloc(size_t count, size_t size);
void *__real_realloc(void *memory, size_t size);
void *__real_aligned_alloc(size_t alignment, size_t size);
int __real_posix_memalign(void **memory, size_t alignment, size_t size);

void *__wrap_malloc(size_t size) {
    n_allocations++;
    return __real_malloc(size);
}
void *__wrap_calloc(size_t count, size_t size) {
    n_allocations++;
    return __real_calloc(count, size);
}
void *__wrap_realloc(void *memory, size_t size) {
    n_allocations++;
    return __real_realloc(memory, size);
}
void *__wrap_aligned_alloc(size_t alignment, size_t size) {
    n_allocations++;
    return __real_aligned_alloc(alignment, size);
}
int __wrap_posix_memalign(void **memory, size_t alignment, size_t size) {
    n_allocations++;
    return __real_posix_memalign(memory, alignment, size);
}
}

void *operator new(size_t size) {
    if (void *memory = __wrap_malloc(size ? size : 1)) return memory;
    throw std::bad_alloc();
}
void operator delete(void *memory) noexcept { std::free(memory); }
void operator delete(void *memory, size_t) noexcept { std::free(memory); }
#endif

namespace {

void check(bool holds, const std::string &what) {
    if (holds) return;
    n_failed++;
    std::cout << "FAILED: " << what << "\n";
}

std::string read_text(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

/// Allocations of a `call`.
template <typename Call>
[[maybe_unused]] long allocations_of(Call call) {
    long before = n_allocations;
    call();
    return n_allocations - before;
}

void check_at_most(long found, long bound, const std::string &what) {
    check(found <= bound, what + ": " + std::to_string(found) + ", more than "
                              + std::to_string(bound));
}

/// The stages of a rate of the V3 in its uniform wind, their kernel instances, and the products
/// of the rate's Jacobian.
void check_work(const KiteSystem &v3) {
    Network net = wire(v3);
    SteppingPlan plan(net);
    long instances = 0;
    const Pass &rate = plan.rates[RESTING];
    for (int k : rate.stages)
        if (const auto *apply = std::get_if<Apply>(&net.stages[k])) {
            instances += apply->count;
            check(std::string(apply->kernel->name) != "profile_wind",
                  "a rate in a uniform wind evaluates the wind's profile");
        }
    Program program = differentiate(net, net.names_of("x."), net.names_of("d."));
    long products = program.products[RESTING].count();
    check_at_most(rate.stages.size(), MAX_STAGES, "stages of a rate");
    check_at_most(instances, MAX_INSTANCES, "kernel instances of a rate");
    check_at_most(products, MAX_PRODUCTS, "products of a Jacobian");
    long reset = 0, targets = 0, single = 0;
    for (const Pass::Run &run : rate.written) reset += run.count;
    for (const Indices &wanted : rate.targets) targets += wanted.size();
    for (const Program::Phase &phase : program.products[RESTING].phases) single += phase.single;
    check_at_most(reset, MAX_RESET, "numbers a rate sets back");
    check_at_most(targets, MAX_TARGETS, "places the kernels of a rate add to");
    check_at_most(single, MAX_SINGLE, "products of a Jacobian taken one by one");
}

[[maybe_unused]] void check_allocations(const KiteSystem &v3) {
    Model model(v3, {VortexSettings{.relaxation = 0.01, .rtol = 1e-6}});
    model.run_settings.aero_interval = 3;
    VectorXd x = model.step(0.05), rate(model.n_states());
    std::vector<double> jacobian(model.jacobian_pattern(false).row.size());
    model.rate(x.data(), false, rate.data());
    model.jacobian(x.data(), false, jacobian.data());
    check(allocations_of([&] { model.rate(x.data(), false, rate.data()); }) == 0,
          "a rate asks for memory");
    check(allocations_of([&] { model.jacobian(x.data(), false, jacobian.data()); }) == 0,
          "a Jacobian asks for memory");
    check(allocations_of([&] { model.step(0.05); }) == 0,
          "a step between two solves asks for memory");
    long solving = 0;
    for (int step = 0; step < 3; step++)
        solving = std::max(solving, allocations_of([&] { model.step(0.05); }));
    check_at_most(solving, MAX_SOLVING, "times a step that solves asks for memory");
    model.run_settings.solver = double(Method::EULER);
    model.run_settings.aero_interval = 0;
    check(allocations_of([&] { model.step(0.05); }) == 0, "a step by Euler asks for memory");
}

} // namespace

int main(int, char **arguments) {
    std::string directory = arguments[1];
    KiteSystem v3 = read_system(read_text(directory + "/v3_structure.yml"),
                                read_text(directory + "/v3_settings.yml"),
                                read_text(arguments[2]));
    check_work(v3);
#ifdef COUNTS_ALLOCATIONS
    check_allocations(v3);
#endif
    return n_failed != 0;
}
