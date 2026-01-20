/**
 * \file test_CommGhosts.cpp
 * \author A. Durocher
 * Test intermediate cells computations for full tree
 * 
 * Leaves are filled with cell center positions, intermediate cells are filled with average values from children, 
 * Intermediate cells should have cell center as values.
 */
#include "gtest/gtest.h"

#include "mpi/ViewCommunicator.h"

#include "amr/AMRmesh.h"
#include "utils/io/AMRMesh_output_vtk.h"

#include "foreach_cell/ForeachCell.h"
#include "foreach_cell/ForeachCell_utils.h"

#include "mpi/GhostCommunicator.h"
#include "UserData.h"
#include "utils/config/ConfigMap.h"

#include "mesh_utils.h"
#include "Multigrid_types.h"

namespace dyablo {
namespace {

using OctantIndex = LightOctree::OctantIndex;
using CellIndex = ForeachCell::CellIndex;
using CellArray_shape = ForeachCell::CellArray_shape;

void create_intermediates( AMRmesh& amr_mesh )
{
  const level_t first_mpi_multigrid_level = 0;
  // Create intermediate storage in LightOctree
  amr_mesh.updateLightOctreeWithIntermediates(first_mpi_multigrid_level);
  // Create intermediate storage and ghostmap in amr_mesh
  amr_mesh.init_intermediates(first_mpi_multigrid_level);
  // Add intermediate ghosts to the LightOctree
  amr_mesh.updateLightOctreeWithIntermediates(first_mpi_multigrid_level);
}



/***
 * Fill cells with cell centers, average to parent cells until level_min and check if value is still cell center. 
 * Values are propagated with getParent and atomic_add through the whole local tree, MPI ghosts are then reduced
 ***/
void test_FullTree_average_children()
{
  using namespace dyablo;

  std::cout << "// =========================================\n";
  std::cout << "// Testing FullTree Average ...\n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  int ndim = 3;
  int level_min = 3;
  int level_max = 7;
  std::shared_ptr<AMRmesh> amr_mesh; //solver->amr_mesh 
  {
    amr_mesh = std::make_shared<AMRmesh>(ndim, ndim, std::array<bool,3>{false,false,false}, level_min, level_max);
    //amr_mesh->setBalanceCodimension(ndim);
    //uint32_t idx = 0;
    //amr_mesh->setBalance(idx,true);
    // mr_mesh->setPeriodic(0);
    // amr_mesh->setPeriodic(1);
    // amr_mesh->setPeriodic(2);
    // amr_mesh->setPeriodic(3);
    //amr_mesh->setPeriodic(4);
    //amr_mesh->setPeriodic(5);

    int local_rank = amr_mesh->getMpiComm().MPI_Comm_rank();

    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1 ,1);      
    amr_mesh->adapt();
    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1 ,1);      
    amr_mesh->adapt();
    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1 ,1);      
    amr_mesh->adapt();
    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1 ,1);      
    amr_mesh->adapt();

    amr_mesh->loadBalance(0);
  }

  uint32_t bx = 4;
  uint32_t by = 4;
  uint32_t bz = 4;
  ConfigMap configMap ("");
  configMap.getValue<uint32_t>("amr", "bx", bx);
  configMap.getValue<uint32_t>("amr", "by", by);
  configMap.getValue<uint32_t>("amr", "bz", bz);
  
  ForeachCell foreach_cell(*amr_mesh, configMap);  
  amr_mesh->getLightOctree(); // Initialize to produce morton_intervals
  create_intermediates( *amr_mesh );
  const int mpi_rank = foreach_cell.get_amr_mesh().getRank();
  UserData U ( configMap, foreach_cell );

  U.new_fields({"px", "dummy", "py", "pz"});

  std::cout << "Initialize User Data..." << std::endl;

  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();

  U.new_intermediate_fields( {"px","py","pz"} );
  enum VarIndex_test{Px,Py,Pz};
  UserData::FieldAccessor Uleaves = U.getAccessor( {{"px", Px}, {"py", Py}, {"pz", Pz}} );
  UserData::FieldAccessor Uintermediates = U.getAccessor_intermediate( {{"px", Px}, {"py", Py}, {"pz", Pz}} );
  auto ghost_comms = mesh_utils::make_ghost_comms(foreach_cell, Uintermediates.getShape(), level_max);
  // Count and list octants per level
  const LightOctree& lmesh = amr_mesh->getLightOctree();
  OctreeByLevel octree_by_level = OctreeByLevel(lmesh, mpi_rank); 

  { // Initialize U
    enum VarIndex_test{Px,Py,Pz,Dummy};
    UserData::FieldAccessor Uin = U.getAccessor( {{"px", Px}, {"py", Py}, {"pz", Pz}, {"dummy", Dummy}} );
    foreach_cell.foreach_cell( "Init_U", Uintermediates.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter( iCell );
      Uin.at(iCell, Px) = c[IX];
      Uin.at(iCell, Py) = c[IY];
      Uin.at(iCell, Pz) = c[IZ];
      Uin.at(iCell, Dummy) = 99;
    });

  }

  for( level_t level = level_min; level <= level_max; level++ )
    mesh_utils::restriction_from_children<Target::LEAVES>(foreach_cell, Uleaves, Uintermediates, octree_by_level, 0, level, kokkos_array<int>(Px,Py,Pz), kokkos_array<int>(Px,Py,Pz));
  for( int level = level_max-1; level >= 0; level-- )
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U, level, {"px", "py", "pz"}, ghost_comms.blockwide);

  int error_count = 0;
  foreach_cell.reduce_intermediate_cell( "test_values", Uintermediates.getShape(),
    KOKKOS_LAMBDA( ForeachCell::CellIndex& iCell, int& error_count )
  {
    auto test_equal = [&](real_t a, real_t b)
    {
      //EXPECT_DOUBLE_EQ(a, b);
      if( a != b )
      {
        error_count++;
        printf("%f != %f\n", a, b);
      }
    };

    auto pos = cells.getCellCenter(iCell);
    test_equal( pos[IX], Uintermediates.at(iCell, Px) );
    test_equal( pos[IY], Uintermediates.at(iCell, Py) );
    test_equal( pos[IZ], Uintermediates.at(iCell, Pz) );    
  }, error_count);

  EXPECT_EQ(0, error_count);
}
} // namespace
} // namespace dyablo

TEST(dyablo, test_FullTree_average_children)
{
  using namespace dyablo;
  test_FullTree_average_children();
}