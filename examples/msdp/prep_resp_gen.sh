#!/bin/bash

# Preparing the input file for the response generation (second-stage prompting)

DIR=`pwd`

TEST_FILE="${TEST_FILE:-pathtotestdata}"
KNOWLEDGE_FILE="${KNOWLEDGE_FILE:-pathtoknowledge}"
PROCESSED_FILE="${PROCESSED_FILE:-pathtoprocesseddata}"

python ${DIR}/tasks/msdp/preprocessing.py \
        --func prepare_input \
        --test_file ${TEST_FILE} \
        --knwl_gen_file ${KNOWLEDGE_FILE} \
        --processed_file ${PROCESSED_FILE}
