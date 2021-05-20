#pragma once

#include "shared/kokkos_shared.h"
#include "shared/FieldManager.h"
#include "shared/HydroState.h"
#include "shared/problems/initRiemannConfig2d.h"

// AMR utils
#include "shared/amr/LightOctree.h"
#include "muscl_block/foreach_cell/AMRBlockForeachCell.h"

// hydro utils
#include "shared/utils_hydro.h"

#include "utils_block.h"

namespace dyablo { 
namespace muscl_block {

/**
 * Simplest CFL computational functor.
 * All cell, whatever level, contribute equally to the CFL condition.
 */
class ComputeDtHydroFunctor {
public: 
  // static method which does it all: create and execute functor
  static void apply(const LightOctree& lmesh,
		    ConfigMap      configMap,
        HydroParams    params,
		    id2index_t     fm,
        blockSize_t    blockSizes,
        DataArrayBlock Uin_,
		    double        &invDt)
  {
    using ForeachCell = AMRBlockForeachCell;
    using CellIndex = ForeachCell::CellIndex;
    using CellArray = ForeachCell::CellArray;

    uint8_t ndim = lmesh.getNdim();
    bool rsst_enabled = params.rsst_enabled;
    bool rsst_cfl_enabled = params.rsst_cfl_enabled;
    real_t rsst_ksi = params.rsst_ksi;
    real_t xmin = params.xmin, ymin = params.ymin, zmin = params.zmin;
    uint32_t bx = blockSizes[IX], by = blockSizes[IY], bz = blockSizes[IZ];
    real_t xmax = params.xmax, ymax = params.ymax, zmax = params.zmax;
    const uint32_t nbOcts = lmesh.getNumOctants();
    const uint32_t nbOctsPerGroup = nbOcts;

    ForeachCell foreach_cell({
      ndim,
      lmesh, 
      bx, by, bz, 
      (xmax - xmin)/bx, (ymax - ymin)/by, (zmax - zmin)/bz,
      nbOctsPerGroup
    });
    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    CellArray Uin = foreach_cell.get_patch_array(Uin_, 0, 0, 0, fm);

    if(ndim==3)
    {
      foreach_cell.reduce_cell( "ComputeDtHydroFunctor", Uin,
        CELL_LAMBDA(const CellIndex& iCell_Uin, real_t& invDt_local)
      {
        auto cellSize = cells.getCellSize(iCell_Uin);
        real_t dx = cellSize[IX];
        real_t dy = cellSize[IY];
        real_t dz = cellSize[IZ];

        HydroState3d uLoc; // conservative variables in current cell
        uLoc[ID] = Uin.at( iCell_Uin, ID );
        uLoc[IP] = Uin.at( iCell_Uin, IP );
        uLoc[IU] = Uin.at( iCell_Uin, IU );
        uLoc[IV] = Uin.at( iCell_Uin, IV );
        uLoc[IW] = Uin.at( iCell_Uin, IW );

        // get primitive variables in current cell
        HydroState3d qLoc; // primitive    variables in current cell
        real_t c = 0;
        computePrimitives(uLoc, &c, qLoc, params);

        real_t vx, vy, vz;
        if (rsst_enabled and rsst_cfl_enabled) {
          vx = c/rsst_ksi + std::abs(qLoc[IU]);
          vy = c/rsst_ksi + std::abs(qLoc[IV]);
          vz = c/rsst_ksi + std::abs(qLoc[IW]);
        } else {
          vx = c + std::abs(qLoc[IU]);
          vy = c + std::abs(qLoc[IV]);
          vz = c + std::abs(qLoc[IW]);
        }

        invDt_local = FMAX(invDt_local, vx / dx + vy / dy + vz / dz);
      }, Kokkos::Max<real_t>(invDt));
    }
    else
    {
      foreach_cell.reduce_cell( "ComputeDtHydroFunctor", Uin,
        CELL_LAMBDA(const CellIndex& iCell_Uin, real_t& invDt_local)
      {
        auto cellSize = cells.getCellSize(iCell_Uin);
        real_t dx = cellSize[IX];
        real_t dy = cellSize[IY];

        HydroState2d uLoc; // conservative variables in current cell
        uLoc[ID] = Uin.at( iCell_Uin, ID );
        uLoc[IP] = Uin.at( iCell_Uin, IP );
        uLoc[IU] = Uin.at( iCell_Uin, IU );
        uLoc[IV] = Uin.at( iCell_Uin, IV );

        // get primitive variables in current cell
        HydroState2d qLoc; // primitive    variables in current cell
        real_t c = 0;
        computePrimitives(uLoc, &c, qLoc, params);

        real_t vx, vy;
        if (rsst_enabled and rsst_cfl_enabled) {
          vx = c/rsst_ksi + std::abs(qLoc[IU]);
          vy = c/rsst_ksi + std::abs(qLoc[IV]);
        } else {
          vx = c + std::abs(qLoc[IU]);
          vy = c + std::abs(qLoc[IV]);
        }

        invDt_local = max(invDt_local, vx / dx + vy / dy);
      }, Kokkos::Max<real_t>(invDt));
    }
  }

};

} // namespace muscl_block
} // namespace dyablo
