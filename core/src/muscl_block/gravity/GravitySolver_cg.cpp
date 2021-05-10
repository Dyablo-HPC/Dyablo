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

constexpr VarIndex CG_IP = (VarIndex)0;
constexpr VarIndex CG_IR = (VarIndex)1;
constexpr VarIndex CG_PHI = (VarIndex)2;

KOKKOS_INLINE_FUNCTION
real_t matprod(const PatchArray& GCdata, const PatchArray& Uin, const CellIndex& iCell_CGdata, VarIndex var)
{
  constexpr int ndim = 3;
  CellIndex iCell_Uin = Uin.convert_index(iCell_CGdata);

  if( iCell_Uin.is_local() )
  {
    real_t res = -6 * GCdata.at( iCell_CGdata, var );
    res += GCdata.at( iCell_CGdata+CellIndex::offset_t{+1,0,0}, var ) + GCdata.at( iCell_CGdata+CellIndex::offset_t{-1,0,0}, var );
    res += GCdata.at( iCell_CGdata+CellIndex::offset_t{0,+1,0}, var ) + GCdata.at( iCell_CGdata+CellIndex::offset_t{0,-1,0}, var );
    if(ndim==3) res += GCdata.at( iCell_CGdata+CellIndex::offset_t{0,0,+1}, var ) + GCdata.at( iCell_CGdata+CellIndex::offset_t{0,0,-1}, var );
    return res ;
  }
  else 
  {
    return GCdata.at( iCell_CGdata, var );

    if( iCell_Uin.is_boundary() )
    {
      return GCdata.at( iCell_CGdata, var );
    }
    else if( iCell_Uin.level_diff() >= 0 )
    {
      return GCdata.at( iCell_Uin, var );
    }
    else
    {
      real_t res = 0;
      int dk_count = (ndim==3)?2:1;
      for( int8_t dk=0; dk<dk_count; dk++ )
      for( int8_t dj=0; dj<=1; dj++ )
      for( int8_t di=0; di<=1; di++ )
      {
          CellIndex iCell_ghost = iCell_Uin.getNeighbor_local({di,dj,dk});
          res += GCdata.at(iCell_ghost, ID);
      }
      int nbCells = 2*2*(dk_count);
      return res/nbCells;
    }
    
  }
}

/// Right-hand term for linear solver : 4 Pi G rho
KOKKOS_INLINE_FUNCTION
real_t b(const PatchArray& Uin, const CellIndex& iCell_CGdata, real_t gravity_constant)
{
  constexpr int ndim = 3;

  CellIndex iCell_Uin = Uin.convert_index(iCell_CGdata);

  if(iCell_Uin.is_boundary())
    return 0;

  if( iCell_Uin.level_diff() >= 0 )
    return gravity_constant*Uin.at(iCell_Uin, ID);
  else
  {
    real_t rho_sum = 0;
    int dk_count = (ndim==3)?2:1;
    for( int8_t dk=0; dk<dk_count; dk++ )
    for( int8_t dj=0; dj<=1; dj++ )
    for( int8_t di=0; di<=1; di++ )
    {
        CellIndex iCell_ghost = iCell_Uin.getNeighbor_local({di,dj,dk});
        rho_sum += Uin.at(iCell_ghost, ID);
    }
    int nbCells = 2*2*(dk_count);
    return gravity_constant*rho_sum/nbCells;
  } 
}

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

  real_t gravity_constant = 0.1;// 4 pi G
  real_t eps = 1;

  ForeachCell foreach_cell({
    ndim,
    lmesh, 
    bx, by, bz, 
    (xmax - xmin)/bx, (ymax - ymin)/by, (zmax - zmin)/bz,
    nbOctsPerGroup
  });

  PatchArray Uin =  foreach_cell.get_patch_array(U_, Ughost_, lmesh, fm);
  PatchArray Uout = foreach_cell.get_patch_array(Uout_, 0, 0, 0, fm);

  // Setup field manager for CGdata
  // TODO : refactor FieldManager 
  int fm_gc_count = 3;
  id2index_t fm_cg; fm_cg[CG_IP] = 0; fm_cg[CG_IR] = 1; fm_cg[CG_PHI] = 2;
  // Allocate global array
  DataArrayBlock CGdata_("CGdata", (bx+2)*(by+2)*(bz+2), fm_gc_count, lmesh.getNumOctants() );
  // Link global Array to PatchArray
  PatchArray CGdata = foreach_cell.get_patch_array(CGdata_, 1, 1, (ndim == 3)?1:0, fm_cg);

  pdata->timers.get("GravitySolver_cg").start();

  Kokkos::View<real_t> R("R");
  auto R_host = Kokkos::create_mirror_view( R );
  foreach_cell.foreach_patch( "Gravity_cg::init_gc",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
  {
    patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
    {
      CGdata.at(iCell_CGdata, CG_PHI) = 0; // x0 = 0
      real_t r = b(Uin, iCell_CGdata, gravity_constant);
      CGdata.at(iCell_CGdata, CG_IR) = r; // r = b-A*x0
      CGdata.at(iCell_CGdata, CG_IP) = r; // p = r
      Kokkos::atomic_add( &R(), r*r );
    });
  });
  Kokkos::deep_copy( R_host, R );
  std::cout << "GC iter 0 " << R_host() << std::endl;
  // Conjugate gradient iteration
  while( R_host() > eps*eps )
  {
    // Compute pAp for alpha
    Kokkos::View<real_t> pAp("pAp");
    foreach_cell.foreach_patch( "Gravity_cg::pAp",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
    {
      patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
      {
        real_t piApi = CGdata.at(iCell_CGdata, CG_IP) * matprod(CGdata, Uin, iCell_CGdata, CG_IP);
        Kokkos::atomic_add( &pAp(), piApi );
      });
    });

    Kokkos::View<real_t> Rnext("Rnext");
    foreach_cell.foreach_patch( "Gravity_cg::alpha",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
    {
      patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
      {
        real_t alpha = R()/pAp();
        CGdata.at(iCell_CGdata, CG_PHI) += alpha*CGdata.at(iCell_CGdata, CG_IP);
        real_t r = CGdata.at(iCell_CGdata, CG_IR) - alpha*matprod(CGdata, Uin, iCell_CGdata, CG_IP);
        CGdata.at(iCell_CGdata, CG_IR) = r;
        Kokkos::atomic_add( &Rnext(), r*r );
      });
    });

    foreach_cell.foreach_patch( "Gravity_cg::beta",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
    {
      patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
      {
        real_t beta = Rnext()/R();
        CGdata.at(iCell_CGdata, CG_IP) = CGdata.at(iCell_CGdata, CG_IR) + beta * CGdata.at(iCell_CGdata, CG_IP);
      });
    });

    Kokkos::deep_copy( R_host, Rnext );
    Kokkos::deep_copy( R, Rnext );

    std::cout << "GC iter   " << R_host() << std::endl;
  }

  // Update force field in U from potential
  foreach_cell.foreach_patch( "Gravity_cg::construct_force_field",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
  {
    patch.foreach_cell(Uout, CELL_LAMBDA(const CellIndex& iCell_Uout)
    { 
      auto size = patch.getCellSize(iCell_Uout);
      CellIndex iCell_CGdata = CGdata.convert_index_nocheck(iCell_Uout);

      auto gradient = [&](ComponentIndex3D dir)
      {
        real_t h = size[dir];
        CellIndex::offset_t offset_L = {}; offset_L[dir] = -1;
        CellIndex::offset_t offset_R = {}; offset_R[dir] = +1;
        real_t phy_R = CGdata.at( iCell_CGdata+offset_R, CG_PHI );
        real_t phy_L = CGdata.at( iCell_CGdata+offset_L, CG_PHI );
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
