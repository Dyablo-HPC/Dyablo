set -xe

root=`pwd`

if [ $# -eq 0 ]
then
    echo "run.sh needs a testcase name"
    exit -1
fi
TESTCASE=$1

cd build/dyablo/test/solver
./test_solver test_${TESTCASE}.ini

#Render is not working in docker
#pvbatch ${root}/ci/render_pvsm.py visu_${TESTCASE}.pvsm ${root}/render.png
