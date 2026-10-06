// SPDX-License-Identifier: Apache-2.0
// Community implementation's diagonal covariance approximation, log2 scale.
uint i=thread_position_in_grid.x,h=i/NB;
if(h>=H) return;
float mean=0,var=0;
for(int d=0;d<128;d++) {
 float x=qc[i*128+d]; mean+=x*stats[h*256+d];var+=x*x*stats[h*256+128+d];
}
float scale=0.08838834764831845f*1.44269504089f;
th[i]=mean*scale+float(TAU_MILLI-100000)*0.001f*sqrt(max(var*scale*scale,0.0f)+1e-6f);
