# Supporting measurements

[Experiment log](../LAB_NOTES.md) · [Study and checks](../README.md)

The top-level JSON Lines files give the standardized measurements. These supplementary JSON files retain the experimental labels, including switches that were removed from the final source. Names starting with `runs/` are trial identifiers. For cases with captured output sequences we publish the ID count and digest in place of the sequence. A `prompt` digest identifies the tokenized input. The integer `text` field in a comparison counts matches. The `reason` field records the stop reason.

The precision files record exploratory comparisons. An early linear interpretation of a tree can select the wrong row. Use [the branch check](../LAB_NOTES.md#checking-the-branch-that-produced-each-answer) and [the final selected rows](../scores.jsonl) for the numerical conclusion. The [window trials](windows/) also include simulated costs. Only the runs with measured first-to-last intervals establish throughput.

## Reference runs and the first comparisons

[primary](baseline/primary.json) · [fact-canon](baseline/fact-canon.json) · [fact-carry](baseline/fact-carry.json) · [fact-broad](baseline/fact-broad.json) · [fact-sampling](baseline/fact-sampling.json) · [fact-foldtest](baseline/fact-foldtest.json) · [fact-shipfirst](baseline/fact-shipfirst.json) · [repetition](baseline/repetition.json)

## Grading by effort and reference configuration

[quality-direct](quality/quality-direct.json) · [quality-high](quality/quality-high.json) · [quality-corrected](quality/quality-corrected.json) · [mgrades](quality/mgrades.json)

## Row hashes, selected paths and branch checks

[aligned](precision/aligned.json) · [groups](precision/groups.json) · [rowflag](precision/rowflag.json) · [rowflag-tree](precision/rowflag-tree.json) · [rowpath](precision/rowpath.json) · [vpath-rows](precision/vpath-rows.json) · [vkqp-rows](precision/vkqp-rows.json) · [vsrep-rows](precision/vsrep-rows.json) · [ringtime-rows](precision/ringtime-rows.json) · [sampling-rows](precision/sampling-rows.json) · [foldtest-rows](precision/foldtest-rows.json) · [shipfirst-rows](precision/shipfirst-rows.json)

## Policy replay and scheduling estimates

[every-A](windows/every-A.json) · [every-B](windows/every-B.json) · [every-C](windows/every-C.json) · [online-A](windows/online-A.json) · [vote-A](windows/vote-A.json) · [positions](windows/positions.json) · [positions-model](windows/positions-model.json)

## Matched windows, projection and state measurements

[fixedwidth](operators/fixedwidth.json) · [dtiles](operators/dtiles.json) · [foldreal](operators/foldreal.json) · [gatezip](operators/gatezip.json) · [hcmid](operators/hcmid.json) · [hcshift](operators/hcshift.json) · [qidxexact](operators/qidxexact.json) · [used-index](operators/used-index.json) · [vbytes](operators/vbytes.json) · [horizon-df8-A-use](operators/horizon-df8-A-use.json) · [horizon-df8-B-use](operators/horizon-df8-B-use.json) · [horizon-u43df-v-c](operators/horizon-u43df-v-c.json)

## Short trials, including slow and rejected variants

[win](screening/win.json) · [rstate](screening/rstate.json) · [ringtime](screening/ringtime.json) · [fork16](screening/fork16.json) · [taps](screening/taps.json) · [memory](screening/memory.json) · [gblend-progress](screening/gblend-progress.json) · [headpanel](screening/headpanel.json) · [freshscreen](screening/freshscreen.json)
