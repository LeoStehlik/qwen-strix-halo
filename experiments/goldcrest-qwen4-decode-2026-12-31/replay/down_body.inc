        const auto* hq=reinterpret_cast<const Q81*>(scratch+offset);
        (void)live;
        TEST(L.d_row==16*sizeof(Q80));
        std::vector<std::vector<float>> truth;
        const size_t words=slots*2048+32;
        for(int v=0;v<banks;v++){
            GPU(hipMemsetAsync(out,0x55,words*4,stream));
            launch(v);GPU(hipStreamSynchronize(stream));
            truth.emplace_back(words);
            GPU(hipMemcpy(truth.back().data(),out,words*4,hipMemcpyDeviceToHost));
            for(size_t j=0;j<words;++j){
                uint32_t bits;std::memcpy(&bits,&truth.back()[j],4);
                TEST((bits==0x55555555)==(j>=words-32));TEST(std::isfinite(truth.back()[j]));
            }
        }
        // Every input in every bank is checked before we time any alternative.
        std::vector<bool> pass(2,false);
        for(int round:{0,1}) {
            if(round && pass[0]) break;
            bool failed=false;
            for(int v=0;v<banks;++v) {
                launch(v);
                GPU(hipMemsetAsync(out,0x55,words*4,stream));
                const dim3 grid(128,slots);
                if(round)halo_q8_register_down<256,1,true><<<grid,256,0,stream>>>(ptr+v*maxgroups,first,count,dest,hq,out,L.down_off);
                else halo_q8_register_down<256,1,false><<<grid,256,0,stream>>>(ptr+v*maxgroups,first,count,dest,hq,out,L.down_off);
                GPU(hipGetLastError());GPU(hipStreamSynchronize(stream));
                std::vector<float> q(words);
                GPU(hipMemcpy(q.data(),out,words*4,hipMemcpyDeviceToHost));
                if(std::memcmp(q.data(),truth[v].data(),words*4)){
                    int c=0;for(size_t j=0;j<words;++j) c+=std::memcmp(&q[j],&truth[v][j],4)!=0;
                    printf("reject %d %d %d %d %d\n",w,kind,round,v,c);fflush(stdout);
                    failed=true;break;
                }
            }
            pass[round]=!failed;
        }
        TEST(pass[0]||pass[1]);
        auto issue=[&](int v,int item){
            auto p=ptr+v*maxgroups;
#define DOWN(N,R) do{ const dim3 grid(2048*16/((N)*(R)),slots); if(pass[0]) halo_q8_register_down<N,R,false><<<grid,N,0,stream>>>(p,first,count,dest,hq,out,L.down_off); else halo_q8_register_down<N,R,true><<<grid,N,0,stream>>>(p,first,count,dest,hq,out,L.down_off);}while(false)
            switch(item){
                case 0:launch(v);break;
                case 1:DOWN(64,1);break;
                case 2:DOWN(128,1);break;
                case 3:DOWN(256,1);break;
                case 4:DOWN(512,1);break;
                case 5:DOWN(64,2);break;
                case 6:DOWN(128,2);break;
                case 7:DOWN(256,2);break;
                case 8:DOWN(512,2);break;
                case 9:DOWN(128,4);break;
                case 10:DOWN(256,4);break;
            }
#undef DOWN
        };
        for(int lap=0;lap<2;++lap)for(int j=0;j<=10;++j) {
            const int item=lap?10-j:j;
            if(!lap&&item)for(int v=0;v<banks;++v) {
                launch(v);GPU(hipMemsetAsync(out,0x55,words*4,stream));
                issue(v,item);GPU(hipGetLastError());GPU(hipStreamSynchronize(stream));
                std::vector<float> q(words);
                GPU(hipMemcpy(q.data(),out,words*4,hipMemcpyDeviceToHost));
                TEST(!std::memcmp(q.data(),truth[v].data(),words*4));
            }
            hipGraph_t graph;hipGraphExec_t executable;
            // Time only the down phase. Validation uses the complete pair.
            native_expert_set_mode(8,2);
            GPU(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
            for(int v=0;v<banks;++v)issue(v,item);
            GPU(hipStreamEndCapture(stream,&graph));
            native_expert_set_mode(8,0);
            GPU(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
            size_t total=0;GPU(hipGraphGetNodes(graph,nullptr,&total));
            TEST(total==banks);
            launch(banks-1);GPU(hipMemsetAsync(out,0x55,words*4,stream));
            GPU(hipGraphLaunch(executable,stream));GPU(hipStreamSynchronize(stream));
            std::vector<float> q(words);
            GPU(hipMemcpy(q.data(),out,words*4,hipMemcpyDeviceToHost));
            TEST(!std::memcmp(q.data(),truth.back().data(),words*4));
            printf("%d %d %d %d %d %d",w,kind,n,lap,item,int(pass[1]));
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
