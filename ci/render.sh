set -xe

root=`pwd`

if [ $# -eq 0 ]
then
    echo "run.sh needs a testcase name"
    exit -1
fi
TESTCASE=$1

cd build/dyablo/test/solver

pvbatch ${root}/ci/render_pvsm.py visu_${TESTCASE}.pvsm ${root}/render.png