#include "MusclBlockUpdate.h"

#include "muscl_block/utils_block.h"
#include "utils/monitoring/Timers.h"

#include "muscl_block/foreach_cell/AMRBlockForeachCell.h"

namespace dyablo { 
namespace muscl_block {

struct MusclBlockUpdate::Data{
  const ConfigMap& configMap;
  const HydroParams& params;  
  const LightOctree& lmesh;
  const id2index_t& fm;
 
  uint32_t bx, by, bz;    
  
  Timers& timers;  
};

MusclBlockUpdate::MusclBlockUpdate(
  const ConfigMap& configMap,
  const HydroParams& params, 
  const LightOctree& lmesh,
  const id2index_t& fm,
  uint32_t bx, uint32_t by, uint32_t bz,
  Timers& timers )
 : pdata(new Data
    {configMap, 
    params, 
    lmesh, 
    fm,
    bx, by, bz,
    timers})
{}

MusclBlockUpdate::~MusclBlockUpdate()
{}

namespace{

};

void MusclBlockUpdate::update(
    DataArrayBlock U_, DataArrayBlock Ughost_,
    DataArrayBlock Uout_, 
    real_t dt)
{
  
  const ConfigMap& configMap = pdata->configMap;
  const HydroParams& params = pdata->params;  
  const LightOctree& lmesh = pdata->lmesh;
  const id2index_t& fm = pdata->fm;

  uint32_t bx = pdata->bx, by = pdata->by, bz = pdata->bz;  
  Timers& timers = pdata->timers; 

  using ForeachCell = AMRBlockForeachCell;
  using PatchArray = typename AMRBlockForeachCell::CellArray;
  using CellIndex = typename AMRBlockForeachCell::CellIndex;

  ForeachCell foreach_cell({lmesh, bx, by, bz});

  // Create abstract PatchArray to access global array from raw DataArrayBlock
  PatchArray Uin =  foreach_cell.get_patch_array(U_, Ughost_, lmesh, fm);
  PatchArray Uout = foreach_cell.get_patch_array(Uout_, fm);

  // Create abstract temporary ghosted arrays for patches 
  PatchArray Ugroup = foreach_cell.allocate_patch_tmp("Ugroup", 2, 2, 2, fm, 5);
  //PatchArray Qgroup = foreach_cell.allocate_patch_tmp(2,2,2,fm,5);
  //PatchArray SlopesX = foreach_cell.allocate_patch_tmp(1,0,0,fm,5);
  //PatchArray SlopesY = foreach_cell.allocate_patch_tmp(0,1,0,fm,5);
  //PatchArray SlopesZ = foreach_cell.allocate_patch_tmp(0,0,1,fm,5);
  //PatchArray Sources = foreach_cell.allocate_patch_tmp(1,1,1,fm,5);

  // Iterate over patches
  foreach_cell.foreach_patch( "MusclBlockUpdate::update",
    KOKKOS_LAMBDA( const ForeachCell::Patch& patch )
  {
    // Copy non ghosted array Uin into temporary ghosted Ugroup with two ghosts
    patch.foreach_cell(Ugroup, [&](const CellIndex& iCell_Ugroup)
    {
      CellIndex iCell_Uin = Uin.convert_index(iCell_Ugroup);
      if( iCell_Uin.is_boundary() )
      {
        assert(false); // non-periodic not implemented yet
      }
      else if( iCell_Uin.level_diff() >= 0 ) 
      {
        // Neighbor is bigger or same size : copy the only neighbor cell
        Ugroup.at(iCell_Ugroup, ID) = Uin.at(iCell_Uin, ID);
        Ugroup.at(iCell_Ugroup, IP) = Uin.at(iCell_Uin, IP);
        Ugroup.at(iCell_Ugroup, IU) = Uin.at(iCell_Uin, IU);
        Ugroup.at(iCell_Ugroup, IV) = Uin.at(iCell_Uin, IV);
        Ugroup.at(iCell_Ugroup, IW) = Uin.at(iCell_Uin, IW);
      }
      else if( iCell_Uin.level_diff() == -1 ) 
      {
        // Neighbor is smaller : get mean of siblings
        int nbCells = 8;
        Ugroup.at( iCell_Ugroup, ID ) = 0;
        Ugroup.at( iCell_Ugroup, IP ) = 0;
        Ugroup.at( iCell_Ugroup, IU ) = 0;
        Ugroup.at( iCell_Ugroup, IV ) = 0;
        Ugroup.at( iCell_Ugroup, IW ) = 0;
        for( int8_t dk=0; dk<=1; dk++ )
        for( int8_t dj=0; dj<=1; dj++ )
        for( int8_t di=0; di<=1; di++ )
        {
            CellIndex iCell_ghost = iCell_Uin.getNeighbor_local({di,dj,dk});
            Ugroup.at( iCell_Ugroup, ID ) += Uin.at(iCell_ghost, ID)/nbCells;
            Ugroup.at( iCell_Ugroup, IP ) += Uin.at(iCell_ghost, IP)/nbCells;
            Ugroup.at( iCell_Ugroup, IU ) += Uin.at(iCell_ghost, IU)/nbCells;
            Ugroup.at( iCell_Ugroup, IV ) += Uin.at(iCell_ghost, IV)/nbCells;
            Ugroup.at( iCell_Ugroup, IW ) += Uin.at(iCell_ghost, IW)/nbCells;
        }
      }
      else assert(false); // Should not happen
    });

    patch.foreach_cell(Uout, [&](const CellIndex& iCell_Uout)
    {
      Uout.at(iCell_Uout, ID) = Ugroup.at(iCell_Uout, ID);
      Uout.at(iCell_Uout, IP) = Ugroup.at(iCell_Uout, IP);
      Uout.at(iCell_Uout, IU) = Ugroup.at(iCell_Uout, IU);
      Uout.at(iCell_Uout, IV) = Ugroup.at(iCell_Uout, IV);
      Uout.at(iCell_Uout, IW) = Ugroup.at(iCell_Uout, IW);

      using o_t = CellIndex::offset_t;

      CellIndex iCell_Ugroup = Ugroup.convert_index(iCell_Uout);
      Uout.at(iCell_Uout, ID) = Ugroup.at(iCell_Ugroup, ID) + 
       (( Ugroup.at(iCell_Ugroup + o_t{-1,0,0}, ID) + Ugroup.at(iCell_Ugroup + o_t{1,0,0}, ID)
        + Ugroup.at(iCell_Ugroup + o_t{0,-1,0}, ID) + Ugroup.at(iCell_Ugroup + o_t{0,1,0}, ID)
        + Ugroup.at(iCell_Ugroup + o_t{0,0,-1}, ID) + Ugroup.at(iCell_Ugroup + o_t{0,0,1}, ID) )
        - 6*Ugroup.at(iCell_Ugroup, ID) ) * dt;
    });

    // // Fill Qgroup
    // patch.foreach_cell(Qgroup, [&](const CellIndex& iCell)
    // {
    //   convert_to_primitives(Ugroup, iCell, Qgroup);
    // });

    // // Fill SlopesXYZ + Sources
    // patch.foreach_cell(Sources, [&](const CellIndex& iCell)
    // {
    //   compute_slopes( Qgroup, iCell, SlopesX, SlopesY, SlopesZ, Sources );
    // });

    // // Compute fluxes and update Uout
    // patch.foreach_cell(Uout, [&](const CellIndex& iCell)
    // {
    //   compute_fluxes_and_update( Ugroup, Qgroup, SlopesX, SlopesY, SlopesZ, Sources, iCell, Uout );
    // });
  });

}

}// namespace dyablo
}// namespace muscl_block