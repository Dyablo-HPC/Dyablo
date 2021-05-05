#include "GravitySolver_cg.h"

#include "muscl_block/utils_block.h"
#include "utils/monitoring/Timers.h"

#include "muscl_block/foreach_cell/AMRBlockForeachCell.h"
#include "shared/utils_hydro.h"


namespace dyablo { 
namespace muscl_block {

struct GravitySolver_cg::Data{
  const ConfigMap& configMap;
  const HydroParams& params;  
  const LightOctree& lmesh;
  const id2index_t fm;
 
  uint32_t bx, by, bz; 
  
  Timers& timers;  

  uint32_t nbOctsPerGroup;
};

GravitySolver_cg::GravitySolver_cg(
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
    timers
    })
{

}

GravitySolver_cg::~GravitySolver_cg()
{}

namespace{

using ForeachCell = AMRBlockForeachCell;
using PatchArray = typename AMRBlockForeachCell::CellArray;
using CellIndex = typename AMRBlockForeachCell::CellIndex;

}// namespace
}// namespace dyablo
}// namespace muscl_block

#include "muscl_block/update/CopyGhostBlockCellData.h"

namespace dyablo { 
namespace muscl_block {
namespace{

} // namespace

void GravitySolver_cg::update_gravity_field(
    DataArrayBlock U_, DataArrayBlock Ughost_,
    DataArrayBlock Uout_)
{
  const HydroParams& params = pdata->params;
  const LightOctree& lmesh = pdata->lmesh;
  uint8_t ndim = lmesh.getNdim();
  const id2index_t& fm = pdata->fm;
  uint32_t bx = pdata->bx, by = pdata->by, bz = pdata->bz;
  real_t xmin = params.xmin, ymin = params.ymin, zmin = params.zmin;
  real_t xmax = params.xmax, ymax = params.ymax, zmax = params.zmax;
  const uint32_t nbOctsPerGroup = lmesh.getNumOctants();

  ForeachCell foreach_cell({
    ndim,
    lmesh, 
    bx, by, bz, 
    (xmax - xmin)/bx, (ymax - ymin)/by, (zmax - zmin)/bz,
    nbOctsPerGroup
  });

  PatchArray Uin =  foreach_cell.get_patch_array(U_, Ughost_, lmesh, fm);
  PatchArray Uout = foreach_cell.get_patch_array(Uout_, 0, 0, 0, fm);

  VarIndex PHI = (VarIndex)0; // alias a random identifier
  id2index_t fm_phi; fm_phi[PHI] = 0;
  PatchArray Phi = foreach_cell.allocate_patch_tmp("Phi", 1, 1, (ndim == 3)?1:0, fm_phi, 1);

  pdata->timers.get("GravitySolver_cg").start();

  // Update force field in U from potential
  foreach_cell.foreach_patch( "Gravity_cg::construct_force_field",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
  {
    patch.foreach_cell(Phi, CELL_LAMBDA(const CellIndex& iCell_Phi)
    {
      Phi.at(iCell_Phi, PHI) = std::abs(patch.getCellCenter(iCell_Phi)[IY]-0.5);
    });

    patch.foreach_cell(Uout, CELL_LAMBDA(const CellIndex& iCell_Uout)
    { 
      auto size = patch.getCellSize(iCell_Uout);
      CellIndex iCell_Phi = Phi.convert_index_nocheck(iCell_Uout);

      auto gradient = [&](ComponentIndex3D dir)
      {
        real_t h = size[dir];
        CellIndex::offset_t offset_L = {}; offset_L[dir] = -1;
        CellIndex::offset_t offset_R = {}; offset_R[dir] = +1;
        real_t phy_R = Phi.at( iCell_Phi+offset_R, PHI );
        real_t phy_L = Phi.at( iCell_Phi+offset_L, PHI );
        Uout.at(iCell_Uout, (VarIndex)(IGX+dir)) = ( phy_R - phy_L ) / (2*h);
      };

      gradient(IX);
      gradient(IY);
      if(ndim==3) gradient(IZ);

    });
  });

  pdata->timers.get("GravitySolver_cg").stop();
}

}// namespace dyablo
}// namespace muscl_block

FACTORY_REGISTER( dyablo::muscl_block::GravitySolverFactory, dyablo::muscl_block::GravitySolver_cg, "GravitySolver_cg" );
