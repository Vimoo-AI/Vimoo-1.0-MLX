// SPDX-License-Identifier: MIT
// Adapted from yshenaw/ComfyUI-SolAttn-MPS (2026), see THIRD_PARTY_LICENSES/SOL_ATTN_MIT.txt and NOTICE.
// Vimoo: MLX Steel helpers, head-major buffers, guarded all-masked softmax.
using namespace mlx::steel;
struct SolExpSubOp {
 template<typename T> METAL_FUNC static T apply(T x,T y) {
   return x == -INFINITY ? T(0) : fast::exp2(x-y);
 }
};
template <bool WEIGHT_DENOMINATOR, typename T, typename AccumType,
      typename STile, typename OTile, int LDV>
METAL_FUNC void sol_accumulate_tile(
    thread STile& scores,
    thread OTile& output,
    threadgroup T* values,
    short values_offset,
    thread AccumType* maximum,
  thread AccumType* denominator,
  uint key_start,
  short key_column,
  uint blocks,
  uint tokens) {
  constexpr short rows_per_thread = STile::kRowsPerThread;
  constexpr short value_tiles = OTile::kTileCols;
  constexpr short key_tiles = STile::kTileCols;
  using MMAFrag = typename STile::MMAFrag_t;
  MMATile<AccumType, 1, 1, MMAFrag> value_tile;

  AccumType next_maximum[rows_per_thread];
  AccumType correction[rows_per_thread];
  STEEL_PRAGMA_UNROLL
  for (short row = 0; row < rows_per_thread; ++row) {
    next_maximum[row] = maximum[row];
  }
  scores.template row_reduce<MaxOp>(next_maximum);
  scores.template row_bin_op<SolExpSubOp>(next_maximum);
  STEEL_PRAGMA_UNROLL
  for (short row = 0; row < rows_per_thread; ++row) {
    correction[row] = next_maximum[row] == -INFINITY
        ? AccumType(1)
        : fast::exp2(maximum[row] - next_maximum[row]);
    maximum[row] = next_maximum[row];
  }

  output.template row_bin_op<MulOp>(correction);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_UNROLL
  for (short value_tile_index = 0; value_tile_index < value_tiles; ++value_tile_index) {
    STEEL_PRAGMA_UNROLL
    for (short key_tile_index = 0; key_tile_index < key_tiles; ++key_tile_index) {
      const short key_offset = key_tile_index * 8;
      const short dim_offset = value_tile_index * 8;
      value_tile.template load<T, 1, 1, LDV, 1>(
          &values[values_offset + key_offset * LDV + dim_offset]);
      simdgroup_barrier(mem_flags::mem_none);
      MMAFrag::mma(
          output.frag_at(0, value_tile_index),
          scores.frag_at(0, key_tile_index),
          value_tile.frag_at(0, 0),
          output.frag_at(0, value_tile_index));
    }
  }

  if constexpr (WEIGHT_DENOMINATOR) {
    STEEL_PRAGMA_UNROLL
    for (short key_tile_index = 0; key_tile_index < key_tiles; ++key_tile_index) {
      STEEL_PRAGMA_UNROLL
      for (short element = 0; element < MMAFrag::kElemCols; ++element) {
        const uint block = key_start + key_column + key_tile_index * 8 + element;
        const uint block_length = block < blocks
            ? min(64u, tokens - block * 64)
            : 0u;
        scores.frag_at(0, key_tile_index)[element] *= AccumType(block_length);
      }
    }
  }

  AccumType tile_sum[rows_per_thread] = {0};
  scores.template row_reduce<SumOp>(tile_sum);
  STEEL_PRAGMA_UNROLL
  for (short row = 0; row < rows_per_thread; ++row) {
    denominator[row] = denominator[row] * correction[row] + tile_sum[row];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T, int BD, int LDK>
METAL_FUNC void sol_route_tile(
  const device float* route_query,
    threadgroup T* keys,
    threadgroup uchar* route_flags,
    uint summary_start,
    uint blocks,
    uint route_query_block,
    float route_threshold,
    float score_scale,
    uint sink_start,
    uint sink_end,
    uint sink_q_start,
    uint sink_q_end,
    uint lane,
    uint simdgroup) {
  constexpr short TD = BD / 8;
  using AccumType = float;
  using MMAFrag = BaseMMAFrag<AccumType, 8, 8>;
  MMATile<AccumType, 1, 1, MMAFrag> route_query_fragment;
  MMATile<AccumType, 1, 2, MMAFrag> route_key_fragment;
  MMATile<AccumType, 1, 2, MMAFrag> route_score_tile;
  route_score_tile.clear();

  const short2 coordinate = MMAFrag::get_coord(lane);
  const short row = coordinate.y;
  const short column = coordinate.x;
  const short key_offset = row * LDK + column;
  if (simdgroup < 4) {
    STEEL_PRAGMA_UNROLL
    for (short dim_tile = 0; dim_tile < TD; ++dim_tile) {
        MMAFrag::load(
          route_query_fragment.frag_at(0, 0),
          &route_query[column + dim_tile * 8], Int<0>{}, Int<1>{});
      route_key_fragment.template load<T, 1, 1, LDK, 1>(
          &keys[key_offset + simdgroup * 16 + dim_tile * 8 * LDK]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(
          route_score_tile, route_query_fragment, route_key_fragment,
          route_score_tile);
    }
    STEEL_PRAGMA_UNROLL
    for (short key_tile_index = 0; key_tile_index < 2; ++key_tile_index) {
      STEEL_PRAGMA_UNROLL
      for (short element = 0; element < MMAFrag::kElemCols; ++element) {
        route_score_tile.frag_at(0, key_tile_index)[element] *= score_scale;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool query_in_sink =
      route_query_block >= sink_q_start && route_query_block < sink_q_end;
  if (simdgroup < 4 && row == 0) {
    STEEL_PRAGMA_UNROLL
    for (short key_tile_index = 0; key_tile_index < 2; ++key_tile_index) {
      STEEL_PRAGMA_UNROLL
      for (short element = 0; element < MMAFrag::kElemCols; ++element) {
        const uint local_block =
            simdgroup * 16 + column + key_tile_index * 8 + element;
        const uint block = summary_start + local_block;
        const bool neighbor =
            abs(int(route_query_block) - int(block)) <= 1;
        const bool sink = block >= sink_start && block < sink_end;
        route_flags[local_block] = block < blocks && (
            query_in_sink || neighbor || sink ||
            route_score_tile.frag_at(0, key_tile_index)[element] > route_threshold
        );
      }
    }
  }
}
