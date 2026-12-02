#!/bin/bash
# Re-run the llama.cpp head cells (ner_bc5cdr cpu+gpu, calendar_json cpu+gpu, sms_spam gpu) on llama.cpp 9c2e0e4.
cd "$(dirname "$0")"
until grep -q "gpu=True" logs_driver/build_9c2e.log && grep -q ALLDONE ../mnn_eval/logs_driver/pinned_loadtest.log; do sleep 15; done
export FULL_DIRNAME=ondevice_full_9c2e0e4 LLAMA_OUT=out_9c2e0e4/head
echo "##### 9c2e0e4 rerun start $(date +%H:%M:%S) #####"
python3 -u run_full.py --cell cpu --tasks ner_bc5cdr calendar_json
python3 -u run_full.py --cell gpu --tasks ner_bc5cdr sms_spam calendar_json
echo "##### 9c2e0e4 rerun ALLDONE $(date +%H:%M:%S) #####"
