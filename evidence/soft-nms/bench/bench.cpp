#include "api.hpp"
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include "reference.hpp"

using Scores = std::vector<float>;
using Clock = std::chrono::steady_clock;
using Mode = cv::SoftNMSMethod;
using Fn = decltype(&cv::stock::softNMSBoxes);
#include "legacy.hpp"

struct Test { std::string name; int n,k; float cutoff=.25f; float threshold=.5f; float sigma=.5f; };
static Frame frame(const Test& t, unsigned seed)
{
    if (t.name == "tf") {
        Frame f;
        for (size_t i=0; i<ref_boxes.size(); i+=4)
            f.boxes.emplace_back(ref_boxes[i],ref_boxes[i+1],ref_boxes[i+2],ref_boxes[i+3]);
        f.scores=ref_probs;
        return f;
    }
    if (t.name.find("data_")==0) {
        std::ifstream in("fixtures/"+t.name.substr(5)+".csv");
        if(!in) throw std::runtime_error(t.name);
        std::string line;
        std::getline(in,line);
        Frame f;
        while(std::getline(in,line)) {
            std::replace(line.begin(),line.end(),',',' ');
            int x,y,w,h; float score;
            if(!(std::istringstream(line)>>x>>y>>w>>h>>score)) throw std::runtime_error(line);
            f.boxes.emplace_back(x,y,w,h);
            f.scores.push_back(score);
        }
        if (f.boxes.empty()) throw std::runtime_error(t.name);
        return f;
    }
    Layout l=t.name=="clustered"?Layout::clustered:t.name=="separated"?Layout::separated:Layout::mixed;
    Distribution d=t.name=="tied"?Distribution::tied:t.name=="sorted"?Distribution::descending:Distribution::random;
    Frame f=makeFrame({"",t.n,t.k,l,d,t.cutoff},seed);
    std::mt19937 rnd(seed+42);
    for(int i=0;i<t.n;++i) {
        if(t.name=="duplicates" || t.name=="all_equal") f.boxes[i]={0,0,48,48};
        if(t.name=="all_equal") f.scores[i]=.9f;
        if(t.name=="hidden") {
            f.boxes[i] = i < t.n/2 ? cv::Rect(1,1,40,40) : cv::Rect(900+i,200,20,20);
            if(i>=t.n/2) f.scores[i]=0;
        }
        if(t.name=="two" || t.name=="four" || t.name=="eight") {
            int mode=t.name=="two"?2:t.name=="four"?4:8;
            f.boxes[i]={100*((i*mode)/t.n)+int(rnd()%3),0,60,60};
        }
        if(t.name=="near") f.boxes[i]={int(rnd()%30),int(rnd()%30),70,70};
        if(t.name=="giants") f.boxes[i]={int(rnd()%350),int(rnd()%350),600,600};
        if(t.name=="outliers" && i%13==0) f.boxes[i]={-1000,-1000,2400,2400};
        if(t.name=="stripes") f.boxes[i]={int(rnd()%500),int(rnd()%500),i%2?400:5,i%2?5:400};
        if(t.name=="subnormal") f.boxes[i]={int(rnd()%4),int(rnd()%4),100,100};
    }
    return f;
}
struct Result { std::vector<int> ids; Scores scores; };
static void run(Fn fn,const Frame& f,const Test& t,Mode m,Result& out) {
    fn(f.boxes,f.scores,out.scores,t.cutoff,t.threshold,out.ids,t.k,t.sigma,m);
}
static volatile size_t sink;
int main(int argc,char**argv) {
    const int rounds=argc>1?std::stoi(argv[1]):5;
    const unsigned seed=argc>2?std::stoul(argv[2]):20261211;
    const std::string suite=argc>3?argv[3]:"main";
    const std::string filter=argc>4?argv[4]:"";
    std::vector<std::pair<std::string,Fn>> entries={{"stock",cv::stock::softNMSBoxes},{"candidate",cv::candidate::softNMSBoxes}};
    #ifndef NATIVE
    if(suite=="explore") {
        entries.push_back({"lazy",cv::lazy::softNMSBoxes});
        entries.push_back({"eager",cv::eager::softNMSBoxes});
    } else if(suite=="historical") entries.push_back({"historical",cv::historical::softNMSBoxes});
    #endif
    std::vector<Test> cases={
        {"tiny",0,0},{"tiny",1,1},{"tiny",8,0},{"tf",38,0,.01f,.5f,1.f},
        {"mixed",64,32},{"mixed",128,32},{"mixed",1024,100},
        {"mixed",8400,1},{"mixed",8400,32},{"mixed",8400,300},{"mixed",8400,1000},
        {"clustered",8400,300},{"separated",8400,300},{"tied",8400,300},
        {"sorted",8400,300},{"filtered",8400,300,.99f},{"no_hits",8400,300,1.f},
        {"duplicates",8400,300},{"all_equal",1024,100,0.f},{"giants",1024,100},
        {"outliers",2048,300},{"stripes",2048,300},{"mixed",1024,0},
        {"subnormal",512,100,0.f,.5f,.5f},{"mixed",25200,300},
        {"mixed",8400,0},{"separated",4096,0},{"giants",512,0,0.f,.2f,100.f},
        {"hidden",8400,300},{"two",8400,300},{"four",8400,300},{"eight",8400,300},
        {"near",8400,300},{"two",1024,0,0.f,.3f,100.f}, {"four",1024,0,0.f,.3f,100.f}
    };
    std::ifstream manifest("fixtures/extra.txt");
    std::string file; int k; float c;
    while(manifest>>file>>k>>c) cases.push_back({"data_"+file,0,k,c});
    std::mt19937 order(seed^1723345);
    std::cout<<"name,n,k,cutoff,method,seed,round,order,variant,selected,iterations,us\n";
    for(auto t:cases) for(Mode m:{Mode::SOFTNMS_LINEAR,Mode::SOFTNMS_GAUSSIAN}) {
        if (suite=="dense" && t.name!="two" && t.name!="four" && t.name!="eight" && t.name!="duplicates" && t.name!="hidden" && t.name!="near" && t.name!="giants" && t.name!="all_equal" && t.name!="clustered") continue;
        if (!filter.empty() && t.name.find(filter)==std::string::npos) continue;
        const bool real=t.name=="tf" || t.name.find("data_")==0;
        const int count=real?1:(t.n<=128?8:rounds<=5?2:5);
        std::vector<Frame> fs;
        for(int i=0;i<count;++i) fs.push_back(frame(t,seed+1009u*i));
        std::vector<Result> outs(entries.size());
        size_t kept=0;
        for(auto& f:fs) {
            for(size_t i=0;i<entries.size();++i) {
                run(entries[i].second,f,t,m,outs[i]);
                if(outs[0].ids!=outs[i].ids || outs[0].scores.size()!=outs[i].scores.size() ||
                  (!outs[i].scores.empty() && std::memcmp(outs[0].scores.data(),outs[i].scores.data(),sizeof(float)*outs[i].scores.size()))) {
                    std::cerr<<"mismatch "<<t.name<<" "<<entries[i].first<<"\n"; return 2;
                }
            }
            kept+=outs[0].ids.size();
        }
        auto measure = [&](int j,int start,int n) {
            size_t hits=0;
            auto begin=Clock::now();
            for(int i=0;i<n;++i) {
                run(entries[j].second,fs[(i+start)%count],t,m,outs[j]);
                hits+=outs[j].ids.size();
            }
            auto end=Clock::now();
            sink=hits;
            return std::chrono::duration<double,std::micro>(end-begin).count()/n;
        };
        double pilot=measure(0,0,1);
        int batch=std::max(1,std::min(20000,static_cast<int>((rounds<=5?180.:1100.)/std::max(.001,pilot))));
        if (batch>=count) batch=batch/count*count;
        std::vector<int> perm;
        for(size_t i=0;i<entries.size();++i) perm.push_back(i);
        for(int r=0;r<rounds;++r) {
            std::shuffle(perm.begin(),perm.end(),order);
            for(size_t pos=0;pos<perm.size();++pos) {
                int j=perm[pos];
                double us=measure(j,r%count,batch);
                std::cout<<std::setprecision(6)<<t.name<<','<<fs[0].scores.size()<<','<<t.k<<','<<t.cutoff<<','<<(int(m)==1?"linear":"gaussian")<<','<<seed<<','<<r<<','<<pos<<','<<entries[j].first<<','<<double(kept)/count<<','<<batch<<','<<std::setprecision(10)<<us<<'\n';
            }
        }
        std::cout.flush();
    }
}
