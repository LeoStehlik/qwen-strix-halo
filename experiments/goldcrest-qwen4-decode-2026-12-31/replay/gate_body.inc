        auto* q=reinterpret_cast<Q81*>(scratch+offset);
        const size_t padded=live+128;
        std::vector<std::vector<unsigned char>> truth(banks,std::vector<unsigned char>(padded));
        for(int v=0;v<banks;++v) {
            GPU(hipMemsetAsync(q,0x55,padded,stream));
            launch(v);GPU(hipGetLastError());GPU(hipStreamSynchronize(stream));
            GPU(hipMemcpy(truth[v].data(),q,padded,hipMemcpyDeviceToHost));
            for(size_t j=live;j<padded;++j)TEST(truth[v][j]==0x55);
        }
        auto issue=[&](int v,int item,bool rounding) {
#define GU(N,P,U) do{ const dim3 grid(16,slots); if(rounding) halo_q8_gu_direct<N,P,U,true><<<grid,N,0,stream>>>(ptr+v*maxgroups,first,count,tokens,(const Q81*)act,q,L.up_off); else halo_q8_gu_direct<N,P,U,false><<<grid,N,0,stream>>>(ptr+v*maxgroups,first,count,tokens,(const Q81*)act,q,L.up_off);}while(false)
            switch(item){
                case 0:launch(v);break;
                case 1:GU(256,2,2);break;
                case 2:GU(256,2,4);break;
                case 3:GU(256,2,8);break;
                case 4:GU(512,1,2);break;
                case 5:GU(512,1,4);break;
                case 6:GU(512,1,8);break;
                case 7:GU(512,2,2);break;
                case 8:GU(512,2,4);break;
                case 9:GU(512,2,8);break;
                case 10:GU(1024,1,4);break;
            }
#undef GU
        };
        bool round=false;
        auto check=[&](int item,int v,bool round) {
            if(hipMemsetAsync(q,0x55,padded,stream)!=hipSuccess)return -1;
            issue(v,item,round);
            if(hipGetLastError()!=hipSuccess||hipStreamSynchronize(stream)!=hipSuccess)return -1;
            std::vector<unsigned char> got(padded);
            if(hipMemcpy(got.data(),q,padded,hipMemcpyDeviceToHost)!=hipSuccess)return -1;
            const auto o=std::mismatch(got.begin(),got.end(),truth[v].begin());
            return o.first==got.end()?0:1+int(o.first-got.begin());
        };
        int first_test=check(1,0,false);TEST(first_test>=0);
        if(first_test){
            round=true;
            printf("round %d %d %d\n",w,kind,first_test);
            int next=check(1,0,true);
            if(next)printf("mismatch %d\n",next);
            TEST(!next);
        }
        for(int lap=0;lap<2;++lap)for(int j=0;j<=10;++j){
            int item=lap?10-j:j;
            if(!lap)for(int v=0;v<banks;++v) {
                int difference=check(item,v,round);
                if(difference)fprintf(stderr,"shape %d %d item %d bank %d difference %d\n",w,kind,item,v,difference);
                TEST(difference==0);
            }
            hipGraph_t graph;hipGraphExec_t executable;
            GPU(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
            for(int v=0;v<banks;++v)issue(v,item,round);
            GPU(hipStreamEndCapture(stream,&graph));
            GPU(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
            size_t total=0;GPU(hipGraphGetNodes(graph,nullptr,&total));
            TEST(total==banks);
            GPU(hipMemsetAsync(q,0x55,padded,stream));
            GPU(hipGraphLaunch(executable,stream));GPU(hipStreamSynchronize(stream));
            std::vector<unsigned char> got(padded);
            GPU(hipMemcpy(got.data(),q,padded,hipMemcpyDeviceToHost));
            TEST(got==truth.back());
            printf("%d %d %d %d %d %d",w,kind,n,lap,item,int(round));
            for(int rep=0;rep<5;++rep){
                GPU(hipEventRecord(a,stream));
                for(int m=0;m<2;++m)GPU(hipGraphLaunch(executable,stream));
                GPU(hipEventRecord(b,stream));GPU(hipStreamSynchronize(stream));
                float ms=0;GPU(hipEventElapsedTime(&ms,a,b));
                printf(" %.6f",ms*1000/(banks*2));
            }
            printf("\n");fflush(stdout);
            GPU(hipGraphExecDestroy(executable)); GPU(hipGraphDestroy(graph));
        }
    }
    puts("checked");
    return 0;
}
