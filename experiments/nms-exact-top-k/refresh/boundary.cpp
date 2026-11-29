#include <opencv2/dnn.hpp>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <vector>
int main() {
 for (int m : {255,256,257,1024}) for(int cap : {m/4,m/4+1}) for(int mode=0;mode<3;++mode) {
  std::vector<cv::Rect> boxes; std::vector<float> scores; std::vector<int> expected(m), got;
  for(int i=0;i<m;++i) { boxes.emplace_back(2*i,0,1,1); scores.push_back(mode==0?0.75f:mode==1?float(i+1)/float(m+1):float((i%5)+1)/6.f); }
  std::iota(expected.begin(),expected.end(),0);
  std::stable_sort(expected.begin(),expected.end(),[&](int a,int b){return scores[a]>scores[b];});
  expected.resize(cap);
  cv::dnn::NMSBoxes(boxes,scores,0.f,0.5f,got,1.f,cap);
  if(got!=expected) {std::cerr << "FAIL " << m << ' ' << cap << ' ' << mode << '\n';return 1;}
  std::cout << "PASS " << m << ' ' << cap << ' ' << mode << '\n';
 }
}
