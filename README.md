# ninfer-all-avx-moe-operator
add Ivy Bridge avx（AVX1 + F16C + SSE4.2）moe operator to ninfer-all. test on ubuntu 24.04 e5-2680v2 X2 cpu, ram 128, p102-100 

prompt : "please introduce yourself" get decode 35～37 tok/s  

cd path to your ninfer-all
then
git apply --3way ninfer_ivybridge_p102.patch
