// SPDX-License-Identifier: Apache-2.0
// Vimoo BF16 summaries; FP32 sums, valid tail length, head-major inputs.
uint d=thread_position_in_grid.x%128;
uint b=(thread_position_in_grid.x/128)%NB;
uint h=thread_position_in_grid.x/(128*NB);
if(h>=H) return;
uint n=min(64,L-int(b)*64);
float qs=0,ks=0,vs=0;
for(uint t=0;t<n;t++) {
 uint i=(h*L+b*64+t)*128+d;
 qs+=float(q[i]); ks+=float(k[i]); vs+=float(v[i]);
}
uint o=(h*NB+b)*128+d;
qc[o]=qs/float(n); kc[o]=bfloat(ks/float(n)); vc[o]=bfloat(vs);
