#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BLAZE_DEVICE __device__
using BlazeStream = cudaStream_t;
#else
#define BLAZE_DEVICE
using BlazeStream = void*;
#endif

namespace {

#ifdef __CUDACC__
constexpr int kThreads = 128;
BLAZE_DEVICE int Lane() { return threadIdx.x; }
BLAZE_DEVICE void Barrier() { __syncthreads(); }
#else
constexpr int kThreads = 1;
int Lane() { return 0; }
void Barrier() {}
#endif

// A label commits the generation, settled bit and predecessor edge together.
// Duplicate slots (including overlapping expansion windows) can race for it.
using Label = unsigned long long;
constexpr Label kSettled = 1ULL << 31;
constexpr Label kEdgeMask = kSettled - 1;

struct Row {
  unsigned int extent : 31;
  unsigned int slack : 1;  // Coefficient of the symbolic penalty in the row dual.
  int list;  // Settled prefix followed by the active frontier. Union parent between rounds.
};

struct Graph {
  const int* ids;
  const double* costs;
  int* owner;
  int* match;
  Label* labels;
  Row* rows;
  double* price;
  int width;
};

// Order lexicographically, never adding a huge floating-point constant to
// real costs. For a sink, key is the free anchor and index is the final edge
// (or the row taking slack). For the frontier, key is the row, index its slot.
struct Choice {
  double value;
  int slack;
  int key;
  int index;
};

BLAZE_DEVICE bool Less(Choice a, Choice b) {
  if (a.slack != b.slack) return a.slack < b.slack;
  if (a.value != b.value) return a.value < b.value;
  if (a.key != b.key) return a.key < b.key;
  return a.index < b.index;
}

struct Minima {
  Choice sink;
  Choice frontier;
};

struct Block {
  int size;
  int current;
  Choice result;
  Minima warps[4];
};
static_assert(sizeof(Block) <= 1024);

#ifdef __CUDACC__
BLAZE_DEVICE Choice Shuffle(Choice x, int offset) {
  return {__shfl_down_sync(0xffffffff, x.value, offset),
          __shfl_down_sync(0xffffffff, x.slack, offset),
          __shfl_down_sync(0xffffffff, x.key, offset),
          __shfl_down_sync(0xffffffff, x.index, offset)};
}

BLAZE_DEVICE Minima WarpMin(Minima m, int offset) {
  for (; offset; offset >>= 1) {
    const Choice sink = Shuffle(m.sink, offset);
    const Choice frontier = Shuffle(m.frontier, offset);
    if (Less(sink, m.sink)) m.sink = sink;
    if (Less(frontier, m.frontier)) m.frontier = frontier;
  }
  return m;
}
#endif

// Only thread zero consumes the result.
BLAZE_DEVICE Minima Reduce(Block& block, Minima local) {
#ifdef __CUDACC__
  local = WarpMin(local, 16);
  if (Lane() % 32 == 0) block.warps[Lane() / 32] = local;
  Barrier();
  if (Lane() < 32) {
    local = WarpMin(block.warps[Lane() % 4], 2);
  }
#else
  (void)block;
#endif
  return local;
}

// A settled parent stores the original signed path cost p, i.e. the reduced
// distance plus u(start) minus u(parent). Its value stays fixed during search.
BLAZE_DEVICE double Path(const Graph& g, int edge, int other) {
  return g.price[edge / g.width] + (g.costs[edge] - g.costs[g.match[other]]);
}

BLAZE_DEVICE void Relax(const Graph& g, Block& block, int first, Label generation,
                        int edge, int other) {
  Label* slot = g.labels + other;
#ifdef __CUDACC__
  Label old = atomicCAS(slot, 0ULL, 0ULL);
#else
  Label old = *slot;
#endif
  const Label proposal = generation | static_cast<Label>(edge);
  for (;;) {
    const bool fresh = (old >> 32) != (generation >> 32);
    if (!fresh) {
      if (old & kSettled) return;
      const int prior = static_cast<int>(old & kEdgeMask);
      const double a = Path(g, edge, other);
      const double b = Path(g, prior, other);
      if (a > b || (a == b && edge >= prior)) return;
    }
#ifdef __CUDACC__
    const Label observed = atomicCAS(slot, old, proposal);
    if (observed != old) {
      old = observed;
      continue;
    }
    if (fresh) g.rows[first + atomicAdd(&block.size, 1)].list = other;
#else
    *slot = proposal;
    if (fresh) g.rows[first + block.size++].list = other;
#endif
    return;
  }
}

BLAZE_DEVICE bool Augment(const Graph& g, Block& block, int first, int start) {
  const Label generation = static_cast<Label>(start + 1) << 32;
  if (Lane() == 0) {
    block.size = 1;
    block.current = start;
    g.rows[first].list = start;
    g.price[start] = 0.0;
    g.labels[start] = generation | kSettled;
  }
  Barrier();
  int settled = 1;
  // On an exact slack tie leave the new row unmatched, preserving existing
  // ownership. A strictly cheaper displacement still wins.
  Choice best = {0.0, 1, -1, start};
  for (;;) {
    const int row = block.current;
    const double path = g.price[row];
    const Choice absent = {0.0, 2, -1, -1};
    Minima local = {{path, 1, row, row}, absent};
    const int extent = g.rows[row].extent;
    for (int slot = Lane(); slot < extent; slot += kThreads) {
      const int edge = row * g.width + slot;
      const int anchor = g.ids[edge];
      if (anchor < 0) continue;
      const int other = g.owner[anchor];
      if (other < 0) {
        const Choice sink = {path + g.costs[edge], 0, anchor, edge};
        if (Less(sink, local.sink)) local.sink = sink;
      } else if (other != row) {
        Relax(g, block, first, generation, edge, other);
      }
    }
    Barrier();

    // Matched columns are tight: v[a] = c(match[j]) - u[j], free v = 0.
    // Thus p[j] + u[j] is the Dijkstra key, with a common shift u(start)
    // omitted from every distance (even when the initial costs are negative).
    for (int i = settled + Lane(); i < block.size; i += kThreads) {
      const int other = g.rows[first + i].list;
      const int edge = static_cast<int>(g.labels[other] & kEdgeMask);
      const Choice candidate = {Path(g, edge, other) + g.price[other],
                                static_cast<int>(g.rows[other].slack), other, i};
      if (Less(candidate, local.frontier)) local.frontier = candidate;
    }
    const Minima minima = Reduce(block, local);
    if (Lane() == 0) {
      if (Less(minima.sink, best)) best = minima.sink;
      const Choice next = minima.frontier;
      // A sink wins an equal-distance tie, irrespective of its anchor ID.
      if (next.slack > best.slack ||
          (next.slack == best.slack && next.value >= best.value)) {
        block.current = -1;
        block.result = best;
      } else {
        const int other = next.key;
        const int edge = static_cast<int>(g.labels[other] & kEdgeMask);
        g.price[other] = Path(g, edge, other);
        g.labels[other] |= kSettled;
        g.rows[first + next.index].list = g.rows[first + settled].list;
        g.rows[first + settled].list = other;
        block.current = other;
      }
    }
    Barrier();
    if (block.current < 0) break;
    ++settled;
  }

  // u' = u + d(sink) - d(row) = best - p. Unsettled duals do not change.
  best = block.result;
  for (int i = Lane(); i < settled; i += kThreads) {
    const int row = g.rows[first + i].list;
    g.rows[row].slack = best.slack;
    g.price[row] = best.value - g.price[row];
  }
  if (Lane() == 0) {
    int edge = best.slack ? -1 : best.index;
    int row = best.slack ? best.index : edge / g.width;
    for (;;) {
      g.match[row] = edge;
      if (edge >= 0) g.owner[g.ids[edge]] = row;
      if (row == start) break;
      edge = static_cast<int>(g.labels[row] & kEdgeMask);
      row = edge / g.width;
    }
  }
  Barrier();
  return best.slack == 0;
}

BLAZE_DEVICE int CompareExchange(int* address, int expected, int desired) {
#ifdef __CUDACC__
  return atomicCAS(address, expected, desired);
#else
  const int old = *address;
  if (old == expected) *address = desired;
  return old;
#endif
}

// Parents only move toward smaller IDs, so concurrent unions cannot cycle.
BLAZE_DEVICE int Root(Row* rows, int row) {
  for (;;) {
    const int parent = CompareExchange(&rows[row].list, row, row);
    if (parent == row) return row;
    row = parent;
  }
}

BLAZE_DEVICE void Expand(const Graph& g, int first, int end, int extent) {
  for (int row = first + Lane(); row < end; row += kThreads) {
    g.rows[row].list = row;
    g.labels[row] = 0;
  }
  Barrier();
  for (int row = first + Lane(); row < end; row += kThreads) {
    const int limit = g.rows[row].extent;
    for (int slot = 0; slot < limit; ++slot) {
      const int anchor = g.ids[row * g.width + slot];
      if (anchor < 0) continue;
      const int neighbor = CompareExchange(&g.owner[anchor], -1, row);
      if (neighbor < 0 || neighbor == row) continue;
      int a = row, b = neighbor;
      for (;;) {
        a = Root(g.rows, a);
        b = Root(g.rows, b);
        if (a == b) break;
        const int high = a > b ? a : b;
        const int low = a > b ? b : a;
        if (CompareExchange(&g.rows[high].list, high, low) == high) break;
      }
    }
  }
  Barrier();
  for (int row = first + Lane(); row < end; row += kThreads) {
    if (g.match[row] >= 0) continue;
    Label* deficient = g.labels + Root(g.rows, row);
#ifdef __CUDACC__
    atomicExch(deficient, 1ULL);
#else
    *deficient = 1;
#endif
  }
  Barrier();
  for (int row = first + Lane(); row < end; row += kThreads) {
    const int limit = g.rows[row].extent;
    for (int slot = 0; slot < limit; ++slot) {
      const int anchor = g.ids[row * g.width + slot];
      if (anchor >= 0) CompareExchange(&g.owner[anchor], row, -1);
    }
    if (g.labels[Root(g.rows, row)]) g.rows[row].extent = extent;
  }
  Barrier();
}

BLAZE_DEVICE void Solve(int image, const int* ends, const int* ids, const double* costs,
                        int* owner, int* match, int* storage, double* price, int batch,
                        int anchors, int width, int base, int three, int five, Block& block) {
  const int first = image ? ends[image - 1] : 0;
  const int end = ends[image];
  if (first == end) return;
  // Legacy callers provide five int32s per row with only int32 alignment.
  // Four words per row leave space for one leading alignment word if needed.
  static_assert(sizeof(Label) + sizeof(Row) == 4 * sizeof(int));
  const int padding = (reinterpret_cast<uintptr_t>(storage) % alignof(Label)) != 0;
  Label* labels = reinterpret_cast<Label*>(storage + padding);
  Graph g = {ids, costs, owner + image * anchors, match, labels,
             reinterpret_cast<Row*>(labels + ends[batch - 1]), price, width};
  for (int row = first + Lane(); row < end; row += kThreads) {
    g.rows[row] = {static_cast<unsigned int>(base), 0, 0};
  }
  for (int round = 0; round < 4; ++round) {
    for (int row = first + Lane(); row < end; row += kThreads) g.labels[row] = 0;
    Barrier();
    bool complete = true;
    for (int row = first; row < end; ++row) {
      if (!Augment(g, block, first, row)) complete = false;
    }
    if (complete || base == width || round == 3) return;
    const int extent = round == 0 ? three : (round == 1 ? five : width);
    Expand(g, first, end, extent);
  }
}

#ifdef __CUDACC__
__global__ void MatchImages(const int* ends, const int* ids, const double* costs,
                            int* owner, int* match, int* storage, double* price,
                            int batch, int anchors, int width, int base, int three, int five) {
  __shared__ Block block;
  Solve(blockIdx.x, ends, ids, costs, owner, match, storage, price, batch, anchors,
        width, base, three, five, block);
}
#endif

}  // namespace

extern "C"
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("default")))
#endif
int MatchSparse(const int* ends, const int* ids, const double* costs,
                int* owner, int* match, int* rows_storage, double* price,
                int batch, int anchors, int width, int base, int three,
                int five, BlazeStream stream) {
#ifdef __CUDACC__
  MatchImages<<<batch, kThreads, 0, stream>>>(
      ends, ids, costs, owner, match, rows_storage, price, batch, anchors, width, base, three, five);
  return cudaGetLastError();
#else
  (void)stream;
  Block block;
  for (int image = 0; image < batch; ++image) {
    Solve(image, ends, ids, costs, owner, match, rows_storage, price, batch, anchors,
          width, base, three, five, block);
  }
  return 0;
#endif
}
