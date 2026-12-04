#include <opencv2/dnn.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using Scores=std::vector<float>;
namespace historical {
#include "nms-frames.hpp"
}
using Frame=historical::Frame;
struct Case {const char* name;int eligible,cap,order,batches,kind;};
// kind=0: exact OpenCV perf fixture; 1: previous clustered 385/384;
// 2 and 3: previous mixed-128 and equal-255 fallback workloads.
constexpr Case cases[]={
 {"fixture_128_32_random",128,32,0,2048,0},
 {"fixture_255_63_random",255,63,0,1024,0},
 {"fixture_255_64_random",255,64,0,1024,0},
 {"fixture_256_64_random",256,64,0,1024,0},
 {"fixture_256_1_random",256,1,0,2048,0},
 {"fixture_256_65_random",256,65,0,1024,0},
 {"fixture_256_255_random",256,255,0,256,0},
 {"fixture_256_0_random",256,0,0,256,0},
 {"fixture_256_64_ascending",256,64,1,1024,0},
 {"fixture_256_64_equal",256,64,2,1024,0},
 {"fixture_8400_32_random",8400,32,0,16,0},
 {"fixture_8400_300_random",8400,300,0,8,0},
 {"fixture_8400_32_ascending",8400,32,1,16,0},
 {"fixture_8400_32_equal",8400,32,2,16,0},
 {"prior_385_384_desc_clustered",385,384,3,96,1},
 {"prior_128_32_mixed",-1,32,0,4096,2},
 {"prior_255_64_equal",255,64,2,1024,3},
};
Frame fixture(const Case& c) {
 Frame f; std::mt19937 rng(0x27cd66b5);
 for(int i=0;i<c.eligible+16;++i){
  const int group=static_cast<int>(rng()%160);
  const int x=(group%16)*42+static_cast<int>(rng()%35);
  const int y=(group/16)*42+static_cast<int>(rng()%35);
  const int size=20+static_cast<int>(rng()%70);
  f.boxes.emplace_back(x,y,size,size+static_cast<int>(rng()%7));
  const unsigned randomScore=rng()%65536;
  float score=0.5f+static_cast<float>(randomScore)/131072.0f;
  if(c.order==1)score=0.5f+0.5f*static_cast<float>(i)/static_cast<float>(c.eligible);
  if(c.order==2)score=0.75f;
  f.scores.push_back(i<c.eligible?score:0.25f);
 }
 return f;
}
Frame clustered385(unsigned seed) {
 Frame f;std::mt19937 rng(seed);int found=0;
 for(int i=0;i<401;++i){
  const int group=static_cast<int>(rng()%12),jitter=5;
  const int x=(group%16)*42+static_cast<int>(rng()%jitter);
  const int y=(group/16)*42+static_cast<int>(rng()%jitter);
  const int size=80+static_cast<int>(rng()%10);
  f.boxes.emplace_back(x,y,size,size+static_cast<int>(rng()%7));
  const float randomScore=0.5f+static_cast<float>(rng()%65536)/131072.0f;
  (void)randomScore;
  const int eligibleByHere=(i+1)*385/401;
  if(eligibleByHere==found){f.scores.push_back(0.25f);continue;}
  f.scores.push_back(1.0f-0.5f*static_cast<float>(found)/385);++found;
 }
 return f;
}
int main(int argc,char**argv){
 if(argc!=2)return 2;auto seed=static_cast<unsigned>(std::stoul(argv[1]));cv::setNumThreads(1);std::cout<<std::setprecision(10);
 for(const Case& c:cases){
  const int nframes=c.kind==0?1:8;const float threshold=c.kind==3?0.f:0.25f;
  std::vector<Frame> frames;frames.reserve(nframes);
  for(int i=0;i<nframes;++i){
   if(c.kind==0)frames.push_back(fixture(c));
   else if(c.kind==1)frames.push_back(clustered385(seed+113u*i));
   else if(c.kind==2)frames.push_back(historical::makeFrame({"small_mixed",128,32,historical::Layout::mixed},seed+113u*i));
   else frames.push_back(historical::makeFrame({"guard_equal_n255_k64",255,64,historical::Layout::separated,historical::Distribution::equal,0.f},seed+113u*i));
  }
  std::vector<int> indices;std::uint64_t digest=14695981039346656037ull;
  for(const auto& f:frames){if(c.eligible>=0 && std::count_if(f.scores.begin(),f.scores.end(),[threshold](float s){return s>threshold;})!=c.eligible) return 3;
   cv::dnn::NMSBoxes(f.boxes,f.scores,threshold,0.5f,indices,1.f,c.cap);
   digest=(digest^indices.size())*1099511628211ull;for(int index:indices)digest=(digest^static_cast<unsigned>(index))*1099511628211ull;
  }
  auto started=std::chrono::steady_clock::now();
  for(int batch=0;batch<c.batches;++batch)for(const auto& f:frames)cv::dnn::NMSBoxes(f.boxes,f.scores,threshold,0.5f,indices,1.f,c.cap);
  const double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-started).count()/(c.batches*frames.size());
  std::cout<<c.name<<','<<c.eligible<<','<<c.cap<<','<<ns<<','<<std::hex<<digest<<std::dec<<'\n';
 }
}
