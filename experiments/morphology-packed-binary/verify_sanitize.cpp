#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
extern "C" int binary_v2(const unsigned char*,unsigned char*,int,int,int,int,int);
extern "C" int binary_v2_packed(const unsigned char*,std::uint64_t*,int,int,int,int,int);
int main() {
    std::mt19937 rng(30163);
    int count=0;
    for (int w: {1,15,31,32,33,63,64,65,127,128,129})
        for (int h: {1,7,8,15,16,17,31})
            for (int k: {3,5,7,9,11,15,21,31})
                for (int op=0;op<=3;++op) {
                    std::vector<unsigned char> src(w*h), bytes(w*h);
                    std::vector<std::uint64_t> packed((w+63)/64*h);
                    for(auto& pixel:src) pixel=static_cast<unsigned char>(rng());
                    if(binary_v2(src.data(),bytes.data(),w,h,k,op,127)
                       || binary_v2_packed(src.data(),packed.data(),w,h,k,op,127)) return 1;
                    for(int y=0;y<h;++y) for(int x=0;x<w;++x)
                        if (bool(bytes[y*w+x])!=bool((packed[y*((w+63)/64)+x/64]>>(x%64))&1)) return 2;
                    ++count;
                }
    std::printf("%d pairs of byte/packed calls passed under ASan and UBSan\n",count);
}
