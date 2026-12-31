#define main submitted_program
#include "bounded_slab_cache.hpp"
#undef main
#include <cstdio>
using MyCache=infra::bslab::BoundedSlabCache
#ifdef GENERIC
<unsigned,unsigned,4>
#endif
;
static bool read_value(MyCache& c,unsigned k,unsigned v){
    auto r=c.find(k);
#ifdef SCALAR
    return r && *r==v;
#else
    return r && r->value==v;
#endif
}
static bool miss(MyCache &c,unsigned k){return !c.find(k);}
int main(){
    std::setbuf(stdout,nullptr);
    MyCache a{};
    const bool fresh=miss(a,1);
    a.insert(1,21,0);
    bool round_trip=read_value(a,1,21);
    bool hit=bool(a.erase(1)) && miss(a,1);
    bool no_op=!a.erase(1);
    a.insert(1,78,0);
    bool reuse=read_value(a,1,78);
    std::printf("fresh=%d read=%d erased=%d absent=%d reuse=%d ",fresh,round_trip,hit,no_op,reuse);
    MyCache b{};
    unsigned count=0;
    for(unsigned i=BASE;i<BASE+CAP;++i) b.insert(i,100+i,0);
    std::printf("inserted ");
    for(unsigned i=BASE;i<BASE+CAP;++i) count+=read_value(b,i,100+i);
    std::printf("full=%u/%u ",count,CAP);
    bool hot=read_value(b,BASE,100+BASE);
    b.insert(BASE+CAP,100+BASE+CAP,0);
    bool admitted=read_value(b,BASE+CAP,100+BASE+CAP);
    bool lru=hot && read_value(b,BASE,100+BASE) && miss(b,BASE+1);
    for(unsigned i=BASE+2;i<BASE+CAP;++i)lru&=read_value(b,i,100+i);
    bool after_erase=bool(b.erase(BASE+2)) && miss(b,BASE+2);
    b.insert(BASE+2,91,0);
    after_erase&=read_value(b,BASE+2,91);
    std::printf("new=%d evict=%d refill=%d\n",admitted,lru,after_erase);
}
