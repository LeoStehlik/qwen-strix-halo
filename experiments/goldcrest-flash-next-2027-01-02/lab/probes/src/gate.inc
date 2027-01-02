template<int NT, int Rows, int Batch, bool Stage, bool Streaming, int Unroll>
__global__ void __launch_bounds__(NT) flash_gate(
        const unsigned long long* __restrict__ ptr, const int* __restrict__ start,
        const int* __restrict__ groups, const int* __restrict__ token,
        const block_q8_1* __restrict__ x, block_q8_1* __restrict__ out, size_t up_bytes) {
    constexpr int Waves=NT/32;
    static_assert(Batch<=Waves && 64%(Rows*Waves)==0);
    static_assert(sizeof(block_q4_K)==144 && sizeof(block_q8_1)==36);
    int g=blockIdx.y;
    if(g>=*groups)return;
    const int first=start[g], last=start[g+1];
    if(first>=last)return;
    const int tid=threadIdx.x, wave=tid/32, lane=tid%32;
    const int tile=lane/16, pair=(lane/4)%4, part=lane%4;
    const auto* base=reinterpret_cast<const uint8_t*>(ptr[g]);
    __shared__ float result[Batch][64];
    __shared__ int stage[Stage?Batch*720:1];
    for(int i=first;i<last;i+=Batch){
        const int count=min(Batch,last-i);
        if(i>first)__syncthreads();
        if constexpr(Stage){
            for(int j=0;j<count;++j) {
                const auto* src=reinterpret_cast<const int*>(x+80*token[i+j]);
                for(int k=tid;k<720;k+=NT)stage[720*j+k]=src[k];
            }
            __syncthreads();
        }
        auto dot=[&](auto columns){
            constexpr int C=decltype(columns)::value;
            const block_q8_1* src[C];
#pragma unroll
            for(int j=0;j<C;++j)src[j]= Stage ? reinterpret_cast<const block_q8_1*>(stage+j*720) : x+80*token[i+j];
#pragma unroll 1
            for(int row=wave;row<64;row+=Waves*Rows) {
                float acc[Rows][C]={};
#pragma unroll Unroll
                for(int k=0;k<5;++k){
                    const int b=2*k+tile;
                    int u[C][2][2];float d[C][2];int sums[C][2];
#pragma unroll
                    for(int j=0;j<C;++j){
#pragma unroll
                        for(int h=0;h<2;++h){
                            const auto& a=src[j][8*b+2*pair+h];
                            const auto* y=reinterpret_cast<const int*>(a.qs)+part;
                            u[j][h][0]=y[0];u[j][h][1]=y[4];d[j][h]=__low2float(a.ds);
                            sums[j][h]=ggml_cuda_dp4a(0x01010101,y[4],ggml_cuda_dp4a(0x01010101,y[0],0));
                        }
                    }
#pragma unroll
                    for(int r=0;r<Rows;++r){
                        int idx=row+r*Waves;
                        const auto* w=reinterpret_cast<const block_q4_K*>(base+(idx>=32?up_bytes:0))+(blockIdx.x*32+(idx%32))*10;
                        const auto* nib=reinterpret_cast<const int*>(w[b].qs)+8*pair+part;
                        int z0=Streaming?__builtin_nontemporal_load(nib):nib[0];
                        int z1=Streaming?__builtin_nontemporal_load(nib+4):nib[4];
                        uint16_t sm[2]; k_scale_min(w[b].scales,pair*2,sm);
                        const float2 dm=__half22float2(w[b].dm);
#pragma unroll
                        for(int j=0;j<C;++j){
                            float ds=0,ms=0;
#pragma unroll
                            for(int h=0;h<2;++h){
                                int sc=(sm[0]>>(8*h))&63, mn=(sm[1]>>(8*h))&63;
                                int v0=(z0>>(h*4))&0x0f0f0f0f, v1=(z1>>(h*4))&0x0f0f0f0f;
                                int q=ggml_cuda_dp4a(v1,u[j][h][1],ggml_cuda_dp4a(v0,u[j][h][0],0));
                                ds+=d[j][h]*(q*sc);
                                ms+=d[j][h]*(sums[j][h]*mn);
                            }
                            acc[r][j]+=dm.x*ds-dm.y*ms;
                        }
                    }
                }
#pragma unroll
                for(int r=0;r<Rows;r++){
#pragma unroll
                    for(int j=0;j<C;++j) {
                        float a=warp_sum(acc[r][j]);
                        if(lane==0)result[j][row+r*Waves]=a;
                    }
                }
            }
        };
        if constexpr(Batch==1)dot(std::integral_constant<int,1>{});
        else if(count==1) dot(std::integral_constant<int,1>{});
        else if(Batch==2||count==2)dot(std::integral_constant<int,2>{});
        else if(count==3)dot(std::integral_constant<int,3>{});
        else dot(std::integral_constant<int,4>{});
        __syncthreads();
        if(wave<count){
            const float gg=result[wave][lane], uu=result[wave][32+lane];
            const float v=(gg/(1.0f+__expf(-gg)))*uu;
            const float amax=warp_max(fabsf(v)),sum=warp_sum(v);
            float scale=q8_1_finite(amax/127.0f);
            auto& dst=out[(i+wave)*20+blockIdx.x];
            dst.qs[lane]=q8_1_quant(v,scale,amax);
            if(!lane)dst.ds=q8_1_ds(scale,sum);
        }
    }
}
