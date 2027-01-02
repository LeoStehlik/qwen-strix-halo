#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
struct Row { double hit, p[7]; };
struct Metric {
    double ms[2]{}, total=0;
};
double price[]={48.824,55.501,61.5615,67.5745,73.9825,80.3725,89.129,96.8945};
Metric cost(const std::vector<Row>& data,double scale,double adapt,double a,int buckets,double future,double shrink){
    Metric m;
    for(int q=0;q<48;q++){
        double counts[8]{}, bad[8]{}, made=16., spent=380.;
        for(int p=0;p<255;){
            auto& v=data[255*q+p];
            int i=0, t=1, bin[7];
            double best=0, value=0, reach=1;
            double rate=std::clamp(made/spent,.023,.072);
            for(;i<7;i++){
                double x=v.p[i];
                int b=(buckets==1)?0:(buckets==2)?(x>.88):(buckets==3)?(i!=0):(buckets==4)?int(std::min(3.,4*x)):i;
                bin[i]=b;
                double change=adapt?std::clamp(bad[b]/(counts[b]+adapt),-1.6,1.6):0.;
                double odds=scale*std::exp(change);
                double cur=x/(x+odds*(1.-x));
                double adj=i<6?future*(v.p[i+1]-.75):0.;
                reach*=cur;
                value+=reach-rate*(price[i+1]-price[i])*(1.+adj);
                if(value>best){best=value;t=i+2;}
            }
            int h=std::min({(int)v.hit,t-1,254-p});
            for(int j=0;j<8;j++){bad[j]*=a;counts[j]*=a;}
            for(int j=0;j<std::min(h+1,t-1);j++){
                int b=bin[j];
                // residual on the initial odds model
                double u=v.p[j]/(v.p[j]+scale*(1.-v.p[j]));
                bad[b]+=u-(h>j);
                counts[b]+=u*(1-u);
            }
            made=made*shrink+1+h; spent=spent*shrink+price[t-1];
            m.ms[q%4==3]+=price[t-1];
            p+=1+h;
        }
    }
    m.total=12240000./(m.ms[0]+m.ms[1]);
    m.ms[0]=9180000./m.ms[0];m.ms[1]=3060000./m.ms[1];return m;
}
int main(){
    std::vector<Row> v(48*255);
    if(fread(v.data(),sizeof(Row),v.size(),stdin)!=v.size())return 1;
    auto run=[&](double scale,double adapt,double a,int buckets,double future,double shrink){
        auto m=cost(v,scale,adapt,a,buckets,future,shrink);
        printf("%.2f %.2f %.3f %d %.2f %.2f %.5f %.5f %.5f\n",scale,adapt,a,buckets,future,shrink,m.ms[0],m.ms[1],m.total);
    };
    for(double scale:{1.25,1.5,1.75,2.,2.25,2.5,2.75,3.0}){
        for(double shrink:{.60,.8,.90,.94,.98,1.})for(double future:{-1.,-.7,-.5,-.35,-.2,0.,.20,.35,.5,.75,1.})
            run(scale,0,.94,1,future,shrink);
        for(double adapt:{.5,1.,2.,4.,8.,12.,16.})for(double a:{.75,.9,.94,.985,1.})for(int b:{1,2,3,4,7})
            run(scale,adapt,a,b,0,.94);
    }
}
