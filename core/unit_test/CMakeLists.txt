#####################################################################
# Fetch Google test
#####################################################################

include(FetchContent)
FetchContent_Declare(
  googletest
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../external/gtest
)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

#####################################################################
#
# function to simplify creating a unit test
#
# Parameters:
#  - UNIT_TEST_NAME : the executable test name
#  - all other arg are expected to be source files
#
#####################################################################
function(dyablo_add_test UNIT_TEST_NAME TEST_MPI)

  add_executable(${UNIT_TEST_NAME} "")
  target_sources(${UNIT_TEST_NAME} PRIVATE
    ${ARGN})

  target_link_libraries(${UNIT_TEST_NAME} PUBLIC
    dyablo_core
    config
    dyablo_units
    Kokkos::kokkos
    monitoring
    BITPIT::BITPIT
    gtest)

  if (DYABLO_USE_MPI)
    target_compile_definitions(${UNIT_TEST_NAME} PUBLIC BITPIT_ENABLE_MPI)
    
    target_link_libraries(${UNIT_TEST_NAME} PUBLIC mpiUtils)
  endif()

  gtest_add_tests(TARGET ${UNIT_TEST_NAME} 
                  EXTRA_ARGS "--gtest_output=xml:gtest_reports/" 
                  TEST_LIST ${UNIT_TEST_NAME}_TEST_LIST )
  set(${UNIT_TEST_NAME}_TEST_LIST ${${UNIT_TEST_NAME}_TEST_LIST} PARENT_SCOPE)

  # add_test(
  #   NAME ${UNIT_TEST_NAME}
  #   COMMAND ./${UNIT_TEST_NAME} --gtest_output=xml:gtest_reports/${UNIT_TEST_NAME}.xml
  #   WORKING_DIRECTORY ${PROJECT_BINARY_DIR}/unit_test/)

  if(DYABLO_USE_MPI)
    if(TEST_MPI)
      add_test(
        NAME "${UNIT_TEST_NAME}_MPI"
        COMMAND cmake -E env
          OMP_NUM_THREADS=4 
          ${MPIEXEC_EXECUTABLE} -np 1 ./${UNIT_TEST_NAME} --gtest_output=xml:gtest_reports/${UNIT_TEST_NAME}_MPI.xml : -np 2 ./${UNIT_TEST_NAME}
        WORKING_DIRECTORY ${PROJECT_BINARY_DIR}/unit_test/)
    endif()
  endif()
  
endfunction(dyablo_add_test)

#####################################################################
#
# here we create our tests
#
#####################################################################
dyablo_add_test(utest_morton_utils OFF
  shared/test_morton_utils.cpp
  main.cpp)

dyablo_add_test(utest_Restriction ON
  amr/test_Restriction.cpp
  main.cpp)
dyablo_add_test(utest_Prolongation ON
  amr/test_Prolongation.cpp
  main.cpp)

dyablo_add_test(utest_AMRmesh ON
  amr/test_AMRmesh.cpp
  main.cpp)

dyablo_add_test(utest_LightOctree OFF
  amr/test_LightOctree.cpp
  main.cpp)

dyablo_add_test(utest_CopyGhostBlockCellData ON 
  legacy/test_CopyGhostBlockCellData.cpp
  main.cpp)

dyablo_add_test(utest_ViewCommunicator ON
  block_data/test_ViewCommunicator.cpp
  main.cpp)

  dyablo_add_test(utest_GhostCommunicator ON
  block_data/test_GhostCommunicator.cpp
  main.cpp)

dyablo_add_test(utest_LoadBalance ON
  block_data/test_LoadBalance.cpp
  main.cpp)

dyablo_add_test(utest_ForeachCell ON
  block_data/test_ForeachCell.cpp
  main.cpp)
  
dyablo_add_test(utest_MapUserData ON
  block_data/test_MapUserData.cpp
  main.cpp)

dyablo_add_test(utest_GravitySolver_cg ON
  gravity/test_GravitySolver_cg.cpp
  main.cpp)

dyablo_add_test(utest_GravitySolver_multigrid ON
  gravity/test_GravitySolver_multigrid.cpp
  main.cpp)

foreach( test "${utest_GravitySolver_cg_TEST_LIST}" )
  set_tests_properties(${test} PROPERTIES TIMEOUT 100) 
endforeach()
set_tests_properties(utest_GravitySolver_cg_MPI PROPERTIES TIMEOUT 100) 

dyablo_add_test(utest_HyperbolicConservativity ON
  hyperbolic/test_HyperbolicConservativity.cpp
  main.cpp)

dyablo_add_test(utest_States ON
  states/test_States.cpp
  main.cpp)

dyablo_add_test(utest_Kokkos_dyablo OFF
  test_Kokkos.cpp
  main.cpp)

dyablo_add_test(utest_BoundaryConditions ON
  boundary_conditions/utest_BoundaryConditions.cpp
  main.cpp)

dyablo_add_test(utest_Particles ON
  particles/test_Particles.cpp
  main.cpp)

dyablo_add_test(utest_Mass_Assignment_Scheme ON
  particles/test_Mass_Assignment_Scheme.cpp
  main.cpp)

## Implementations registered to a factory that are contained in a separate static library have to be thourouhly tested
add_library( RegisteringFactory_impl_lib STATIC utils/RegisteringFactory_impl_to_register.cpp )
#target_link_libraries( RegisteringFactory_impl_lib PRIVATE shared )
dyablo_add_test(utest_RegisteringFactory OFF
  utils/test_RegisteringFactory.cpp
  main.cpp)
target_link_libraries( utest_RegisteringFactory PUBLIC RegisteringFactory_impl_lib )

dyablo_add_test(utest_units OFF
  utils/test_units.cpp
  main.cpp)

dyablo_add_test(utest_MpiComm ON
  utils/test_MpiComm.cpp
  main.cpp)

dyablo_add_test(utest_Restart ON
  test_restart.cpp
  main.cpp)

dyablo_add_test(utest_UserData ON
  block_data/test_UserData.cpp
  main.cpp)

dyablo_add_test(utest_FullTree ON
  block_data/test_FullTree.cpp
  main.cpp)
