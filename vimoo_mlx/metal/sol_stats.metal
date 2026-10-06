// SPDX-License-Identifier: Apache-2.0
uint d=thread_position_in_grid.x%128, h=thread_position_in_grid.x/128;
if(h>=H) return;
float sum=0;
for(int b=0;b<NB;b++) sum+=float(kc[(h*NB+b)*128+d]);
float mean=sum/float(NB),var=0;
for(int b=0;b<NB;b++) {float x=float(kc[(h*NB+b)*128+d])-mean;var+=x*x;}
stats[h*256+d]=mean;stats[h*256+128+d]=var/float(NB);
