#!/bin/bash

set -x
core_arch=$1
OP_NAME="new_test"
rm -f *.o

if [ $core_arch == "mix" ]
then
    ccec -std=c++17 -c -O2 ${OP_NAME}.cce -o ${OP_NAME}_mix_aiv.o \
        --cce-aicore-arch=dav-c310-vec --cce-aicore-only \
        -mllvm -cce-aicore-function-stack-size=16000 \
        -mllvm -cce-aicore-record-overflow=false \
        -mllvm -cce-aicore-addr-transform \
        -mllvm --cce-aicore-jump-expand=true
    ccec -std=c++17 -c -O2 ${OP_NAME}.cce -o ${OP_NAME}_mix_aic.o \
        --cce-aicore-arch=dav-c310-cube --cce-aicore-only \
        -mllvm -cce-aicore-function-stack-size=16000 \
        -mllvm -cce-aicore-record-overflow=false \
        -mllvm -cce-aicore-addr-transform \
        -mllvm --cce-aicore-jump-expand=true
    ld.lld -Ttext=0 ${OP_NAME}_mix_aic.o ${OP_NAME}_mix_aiv.o -static -o ${OP_NAME}.o
else
    ccec -std=c++17 -c -O2 ${OP_NAME}.cce -o ${OP_NAME}_mix.o \
        --cce-aicore-arch=$core_arch --cce-aicore-only \
        -mllvm -cce-aicore-function-stack-size=16000 \
        -mllvm -cce-aicore-record-overflow=false \
        -mllvm -cce-aicore-addr-transform \
        -mllvm --cce-aicore-jump-expand=true

    ld.lld -Ttext=0 ${OP_NAME}_mix.o -static -o ${OP_NAME}.o
fi

EXECUTABLE="test_template"
rm -f ${EXECUTABLE}

g++ -std=c++17 -g -I.. -o ${EXECUTABLE} ${EXECUTABLE}.cpp \
    -I"$CANN_INC" -I${ASCEND_HOME_PATH}/x86_64-linux/include/experiment/msprof -I/usr/local/Ascend/driver/ -L"$CANN_LIB" -L/usr/local/Ascend/driver/lib64/driver \
    -lrt -pthread -lruntime -lascendcl -lascend_hal -lc_sec