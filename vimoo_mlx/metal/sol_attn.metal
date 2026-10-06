// SPDX-License-Identifier: MIT
// MLX adaptation; provenance and modifications in NOTICE.
using T = bfloat;
constexpr int BD=128, BQ=32, TGP_SIZE=128;
const uint tokens=L, heads=H, blocks=(L+63)/64;
const uint sink_start=SINK, sink_end=blocks, sink_q_start=SINK, sink_q_end=blocks;
const ulong sq_b=H*L*128, sq_t=128, sq_h=L*128;
const ulong sk_b=sq_b, sk_t=sq_t, sk_h=sq_h, sv_b=sq_b, sv_t=sq_t, sv_h=sq_h;
const float scale=0.08838834764831845f;
const uint lane=thread_index_in_simdgroup, simdgroup=simdgroup_index_in_threadgroup;
const uint group=threadgroup_position_in_grid.x;
const device bfloat *Q=q, *K=k, *V=v, *KC=kc, *VC=vc;
const device float *QC=qc;
auto thresholds=th;
device bfloat *O=out;
  constexpr short BK = 64;
  constexpr short LDQ = BD + 8;
  constexpr short LDK = BK + 8;
  constexpr short LDV = BD + 8;
  constexpr short TD = BD / 8;
  constexpr short TK = BK / 8;
  using AccumType = float;
  using MMAFrag = BaseMMAFrag<AccumType, 8, 8>;
  using QLoader = BlockLoaderT<T, BQ, BD, LDQ, 1, 1, TGP_SIZE>;
  using KLoader = BlockLoaderT<T, BK, BD, 1, LDK, 0, TGP_SIZE>;
  using VLoader = BlockLoaderT<T, BK, BD, LDV, 1, 0, TGP_SIZE>;

  const uint query_tiles = (tokens + BQ - 1) / BQ;
  const uint query_tile = group % query_tiles;
  const uint batch_head = group / query_tiles;
  const uint head = batch_head % heads;
  const uint batch = batch_head / heads;
  const uint query_start = query_tile * BQ;
  const uint query_size = min(uint(BQ), tokens - query_start);
  const uint route_query_block = query_start / 64;

  Q += batch * sq_b + query_start * sq_t + head * sq_h;
  K += batch * sk_b + head * sk_h;
  V += batch * sv_b + head * sv_h;
  QC += ((ulong(batch) * heads + head) * blocks + route_query_block) * BD;
  KC += (ulong(batch) * heads + head) * blocks * BD;
  VC += (ulong(batch) * heads + head) * blocks * BD;
  thresholds += (ulong(batch) * heads + head) * blocks + route_query_block;
  O += ((ulong(batch) * heads + head) * tokens + query_start) * BD;

  threadgroup T query_shared[BQ * LDQ];
  threadgroup T key_value_shared[LDK * BD];
  threadgroup T* keys = key_value_shared;
  threadgroup T* values = key_value_shared;
  threadgroup uchar* route_flags =
      reinterpret_cast<threadgroup uchar*>(key_value_shared);

  QLoader query_loader(Q, int(sq_t), query_shared, simdgroup, lane);
  if (query_size < BQ) {
    query_loader.load_safe(short2(BD, query_size));
  } else {
    query_loader.load_unsafe();
  }

  MMATile<AccumType, 1, 1, MMAFrag> query_tile_fragment;
  MMATile<AccumType, 1, TK, MMAFrag> key_tile_fragment;
  MMATile<AccumType, 1, TK, MMAFrag> score_tile;
  MMATile<AccumType, 1, TD, MMAFrag> output_tile;
  output_tile.clear();

  const short2 coordinate = MMAFrag::get_coord(lane);
  const short row = coordinate.y;
  const short column = coordinate.x;
  const short query_row = 8 * simdgroup;
  const short query_offset = (query_row + row) * LDQ + column;
  const short key_offset = row * LDK + column;
  const short value_offset = row * LDV + column;
  constexpr short rows_per_thread = decltype(score_tile)::kRowsPerThread;
  const AccumType score_scale = AccumType(scale * 1.44269504089f);
  const float route_threshold = thresholds[0];
  AccumType maximum[rows_per_thread];
  AccumType denominator[rows_per_thread] = {0};
  STEEL_PRAGMA_UNROLL
  for (short index = 0; index < rows_per_thread; ++index) {
    maximum[index] = -INFINITY;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Unrouted blocks use K centroids and V sums, matching the Triton forward.
  for (uint summary_start = 0; summary_start < blocks; summary_start += BK) {
    const uint summary_count = min(uint(BK), blocks - summary_start);
    KLoader key_loader(KC + ulong(summary_start) * BD, BD, keys, simdgroup, lane);
    VLoader value_loader(VC + ulong(summary_start) * BD, BD, values, simdgroup, lane);
    key_loader.load_safe(short2(BD, summary_count));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    score_tile.clear();
    STEEL_PRAGMA_UNROLL
    for (short dim_tile = 0; dim_tile < TD; ++dim_tile) {
      query_tile_fragment.template load<T, 1, 1, LDQ, 1>(
          &query_shared[query_offset + dim_tile * 8]);
      key_tile_fragment.template load<T, 1, 1, LDK, 1>(
          &keys[key_offset + dim_tile * 8 * LDK]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(score_tile, query_tile_fragment, key_tile_fragment, score_tile);
    }
    STEEL_PRAGMA_UNROLL
    for (short key_tile_index = 0; key_tile_index < TK; ++key_tile_index) {
      STEEL_PRAGMA_UNROLL
      for (short element = 0; element < MMAFrag::kElemsPerFrag; ++element) {
        score_tile.frag_at(0, key_tile_index)[element] *= score_scale;
      }
    }

    // Route scores and summary QK both consume KC. Reuse KC storage for flags
    // only after both calculations have finished, then retain flags in a
    // register mask before V/exact loads overwrite the shared buffer.
    sol_route_tile<T, BD, LDK>(
      QC, keys, route_flags, summary_start, blocks,
        route_query_block, route_threshold, score_scale,
        sink_start, sink_end, sink_q_start, sink_q_end, lane, simdgroup);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong route_mask = 0;
    for (uint local_block = 0; local_block < summary_count; ++local_block) {
      route_mask |= ulong(route_flags[local_block] != 0) << local_block;
    }

    STEEL_PRAGMA_UNROLL
    for (short key_tile_index = 0; key_tile_index < TK; ++key_tile_index) {
      const uint block_column = summary_start + column + key_tile_index * 8;
      STEEL_PRAGMA_UNROLL
      for (short element = 0; element < MMAFrag::kElemCols; ++element) {
        const uint block = block_column + element;
        if (block >= blocks || ((route_mask >> (block - summary_start)) & 1ul)) {
          score_tile.frag_at(0, key_tile_index)[element] = -INFINITY;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    value_loader.load_safe(short2(BD, summary_count));
    sol_accumulate_tile<true, T, AccumType,
              decltype(score_tile), decltype(output_tile), LDV>(
      score_tile, output_tile, values, value_offset, maximum, denominator,
      summary_start, column, blocks, tokens);

    // Consume exact blocks while this summary group's route mask is in registers.
    for (uint local_key_block = 0; local_key_block < summary_count; ++local_key_block) {
      if (((route_mask >> local_key_block) & 1ul) == 0) {
        continue;
      }
      const uint key_start = (summary_start + local_key_block) * BK;
      const uint key_count = min(uint(BK), tokens - key_start);
      KLoader exact_key_loader(
          K + ulong(key_start) * sk_t, int(sk_t), keys, simdgroup, lane);
      VLoader exact_value_loader(
          V + ulong(key_start) * sv_t, int(sv_t), values, simdgroup, lane);
      if (key_count < BK) {
        exact_key_loader.load_safe(short2(BD, key_count));
      } else {
        exact_key_loader.load_unsafe();
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      score_tile.clear();
      STEEL_PRAGMA_UNROLL
      for (short dim_tile = 0; dim_tile < TD; ++dim_tile) {
        query_tile_fragment.template load<T, 1, 1, LDQ, 1>(
            &query_shared[query_offset + dim_tile * 8]);
        key_tile_fragment.template load<T, 1, 1, LDK, 1>(
            &keys[key_offset + dim_tile * 8 * LDK]);
        simdgroup_barrier(mem_flags::mem_none);
        tile_matmad(score_tile, query_tile_fragment, key_tile_fragment, score_tile);
      }
      STEEL_PRAGMA_UNROLL
      for (short key_tile_index = 0; key_tile_index < TK; ++key_tile_index) {
        STEEL_PRAGMA_UNROLL
        for (short element = 0; element < MMAFrag::kElemCols; ++element) {
          score_tile.frag_at(0, key_tile_index)[element] *= score_scale;
        }
      }
      if (key_count < BK) {
        STEEL_PRAGMA_UNROLL
        for (short key_tile_index = 0; key_tile_index < TK; ++key_tile_index) {
          const short key_column = column + key_tile_index * 8;
          STEEL_PRAGMA_UNROLL
          for (short element = 0; element < MMAFrag::kElemCols; ++element) {
            if (key_column + element >= key_count) {
              score_tile.frag_at(0, key_tile_index)[element] = -INFINITY;
            }
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (key_count < BK) {
        exact_value_loader.load_safe(short2(BD, key_count));
      } else {
        exact_value_loader.load_unsafe();
      }
      sol_accumulate_tile<false, T, AccumType,
                          decltype(score_tile), decltype(output_tile), LDV>(
          score_tile, output_tile, values, value_offset, maximum, denominator,
          0, 0, blocks, tokens);
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short index = 0; index < rows_per_thread; ++index) {
    if (maximum[index] == -INFINITY) {
      denominator[index] = AccumType(1);
    }
  }
  output_tile.template row_bin_op<DivOp>(denominator);
  device T* output_ptr = O + ulong(query_row + row) * BD + column;
  if (query_row + row < query_size) {
    output_tile.template store_safe<T, 1, 1>(
        output_ptr, BD, short2(BD - column, query_size - (query_row + row)));
  }
