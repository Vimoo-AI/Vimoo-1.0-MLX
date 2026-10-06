// SPDX-License-Identifier: Apache-2.0
#pragma clang fp contract(off)
const uint lane = thread_index_in_simdgroup;
const uint pair = thread_position_in_grid.x / 32;
const uint length = NI + NT;
if (pair >= H * length) return;
const uint token = pair % length;
const uint head = pair / length;
const uint d = lane * 4;
const bool image = token < NI;
const uint t = image ? token : token - NI;
const device bfloat* qp = image ? qi : qt;
const device bfloat* kp = image ? ki : kt;
const device bfloat* vp = image ? vi : vt;
const ulong qo = image ? head * qi_strides[1] + t * qi_strides[2] : head * qt_strides[1] + t * qt_strides[2];
const ulong ko = image ? head * ki_strides[1] + t * ki_strides[2] : head * kt_strides[1] + t * kt_strides[2];
const ulong vo = image ? head * vi_strides[1] + t * vi_strides[2] : head * vt_strides[1] + t * vt_strides[2];
const ulong qs = image ? qi_strides[3] : qt_strides[3];
const ulong ks = image ? ki_strides[3] : kt_strides[3];
const ulong vs = image ? vi_strides[3] : vt_strides[3];
const device float* qw = image ? qiw : qtw;
const device float* kw = image ? kiw : ktw;
float4 qvalue, kvalue, vvalue, qweight, kweight;
for (uint j = 0; j < 4; ++j) {
  qvalue[j] = float(qp[qo + (d + j) * qs]);
  kvalue[j] = float(kp[ko + (d + j) * ks]);
  vvalue[j] = float(vp[vo + (d + j) * vs]);
  qweight[j] = qw[d + j];
  kweight[j] = kw[d + j];
}
const float4 qsq = qvalue * qvalue, ksq = kvalue * kvalue;
float qsum = ((qsq[0] + qsq[1]) + qsq[2]) + qsq[3];
float ksum = ((ksq[0] + ksq[1]) + ksq[2]) + ksq[3];
// Adjacent pair tree matches the original FP32 reduction, not simd_sum.
for (ushort shift = 1; shift < 32; shift *= 2) {
  qsum += simd_shuffle_down(qsum, shift);
  ksum += simd_shuffle_down(ksum, shift);
}
const float qscale = metal::precise::rsqrt(simd_broadcast(qsum, 0) / 128.0f + 1e-6f);
const float kscale = metal::precise::rsqrt(simd_broadcast(ksum, 0) / 128.0f + 1e-6f);
// Retain the BF16 boundary between normalization and rotary embedding.
qvalue = float4(bfloat4((qvalue * qscale) * qweight));
kvalue = float4(bfloat4((kvalue * kscale) * kweight));
if (image) {
  const float c0 = cosine[t * 64 + d / 2], s0 = sine[t * 64 + d / 2];
  const float c1 = cosine[t * 64 + d / 2 + 1], s1 = sine[t * 64 + d / 2 + 1];
  qvalue = float4(qvalue[0] * c0 - qvalue[1] * s0, qvalue[1] * c0 + qvalue[0] * s0,
                  qvalue[2] * c1 - qvalue[3] * s1, qvalue[3] * c1 + qvalue[2] * s1);
  kvalue = float4(kvalue[0] * c0 - kvalue[1] * s0, kvalue[1] * c0 + kvalue[0] * s0,
                  kvalue[2] * c1 - kvalue[3] * s1, kvalue[3] * c1 + kvalue[2] * s1);
}
const ulong out = (ulong(head) * length + token) * 128 + d;
for (uint j = 0; j < 4; ++j) {
  qout[out + j] = bfloat(qvalue[j]);
  kout[out + j] = bfloat(kvalue[j]);
  vout[out + j] = bfloat(vvalue[j]);
}
