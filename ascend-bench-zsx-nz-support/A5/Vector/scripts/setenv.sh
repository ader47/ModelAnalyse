# 设置核心环境变量
export CANN_DIR=/usr/local/Ascend/latest
export ASCEND_HOME_PATH=${CANN_DIR}
export ASCEND_PROCESS_LOG_PATH=/home/xxz/log/
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/x86_64-linux/lib64/:$LD_LIBRARY_PATH
source ${ASCEND_HOME_PATH}/bin/setenv.bash