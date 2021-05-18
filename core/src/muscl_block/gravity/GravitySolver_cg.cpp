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
real_t get_value(const PatchArray& U, const CellIndex& iCell_U, VarIndex var)
{
  constexpr int ndim = 3;
  if( iCell_U.is_boundary() )
    return 0;
  else if( iCell_U.level_diff() >= 0 )
  {
    return U.at(iCell_U, var);
  }
  else
  {
    real_t sum = 0;
    int dk_count = (ndim==3)?2:1;
    for( int8_t dk=0; dk<dk_count; dk++ )
    for( int8_t dj=0; dj<=1; dj++ )
    for( int8_t di=0; di<=1; di++ )
    {
        CellIndex iCell_ghost = iCell_U.getNeighbor_local({di,dj,dk});
        sum += U.at(iCell_ghost, var);
    }
    int nbCells = 2*2*(dk_count);
    return sum/nbCells;
  } 
}

KOKKOS_INLINE_FUNCTION
real_t matprod(const PatchArray& GCdata, const PatchArray& Uin, const CellIndex& iCell_CGdata, VarIndex var, real_t dx, real_t dy, real_t dz)
{
  constexpr int ndim = 3;

  Kokkos::Array<real_t, 3> ddir { dx, dy, dz };

  real_t res = 0;
  for( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    CellIndex::offset_t off_L{}; off_L[dir] = -1;
    CellIndex::offset_t off_R{}; off_R[dir] = +1;
    CellIndex iCell_L = iCell_CGdata.getNeighbor_ghost(off_L, Uin);
    CellIndex iCell_R = iCell_CGdata.getNeighbor_ghost(off_R, Uin);
    real_t hl = ddir[dir];
    real_t hr = ddir[dir];
    // If neighbor is bigger h (which was dx_small) becomes ( dx_small/2 + dx_big/2 = 3/2*dx_small )
    if( iCell_L.level_diff()==1 ) hl *= 1.5; 
    if( iCell_R.level_diff()==1 ) hr *= 1.5; 

    real_t dvar_L = (GCdata.at(iCell_CGdata, var) - get_value( GCdata, iCell_L, var ) )/hl;
    real_t dvar_R = (get_value( GCdata, iCell_R, var ) - GCdata.at(iCell_CGdata, var) )/hr;   

    res += (dvar_R - dvar_L)/( (hl+hr)/2 );
  }
  return -res;
}

/// Right-hand term for linear solver : 4 Pi G rho
KOKKOS_INLINE_FUNCTION
real_t b(const PatchArray& Uin, const CellIndex& iCell_Uin, real_t gravity_constant)
{
  return -gravity_constant*Uin.at(iCell_Uin, ID);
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

  real_t gravity_constant = 10;// 4 pi G
  real_t eps = 100;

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
  DataArrayBlock CGdata_("CGdata", bx*by*bz, fm_gc_count, lmesh.getNumOctants() );
  // Link global Array to PatchArray
  PatchArray CGdata = foreach_cell.get_patch_array(CGdata_, 0, 0, 0, fm_cg);

  pdata->timers.get("GravitySolver_cg").start();

  Kokkos::View<real_t> R("R");
  auto R_host = Kokkos::create_mirror_view( R );
  foreach_cell.foreach_patch( "Gravity_cg::init_gc",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
  {
    patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
    {
      CGdata.at(iCell_CGdata, CG_PHI) = Uout.at(iCell_CGdata, IGPHI);
    });
  });
  foreach_cell.foreach_patch( "Gravity_cg::init_gc",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
  {
    patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
    {
      auto cell_size = patch.getCellSize(iCell_CGdata);
      real_t r = b(Uin, iCell_CGdata, gravity_constant)-matprod(CGdata, Uin, iCell_CGdata, CG_PHI, cell_size[IX], cell_size[IY], cell_size[IZ]);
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
        auto cell_size = patch.getCellSize(iCell_CGdata);

        real_t pi = CGdata.at(iCell_CGdata, CG_IP) ;
        real_t Api = matprod(CGdata, Uin, iCell_CGdata, CG_IP, cell_size[IX], cell_size[IY], cell_size[IZ]) ;
        real_t piApi = pi*Api;
        Kokkos::atomic_add( &pAp(), piApi );
      });
    });

    Kokkos::View<real_t> Rnext("Rnext");
    foreach_cell.foreach_patch( "Gravity_cg::alpha",
    PATCH_LAMBDA( const ForeachCell::Patch& patch )
    {
      patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
      {
        auto cell_size = patch.getCellSize(iCell_CGdata);
        real_t alpha = R()/pAp();
        CGdata.at(iCell_CGdata, CG_PHI) += alpha*CGdata.at(iCell_CGdata, CG_IP);
        real_t r = CGdata.at(iCell_CGdata, CG_IR) - alpha*matprod(CGdata, Uin, iCell_CGdata, CG_IP, cell_size[IX], cell_size[IY], cell_size[IZ]);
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

  // {
  //   Kokkos::View<real_t> Rres("Rres");
  //   foreach_cell.foreach_patch( "Gravity_cg::verify_res",
  //     PATCH_LAMBDA( const ForeachCell::Patch& patch )
  //   {
  //     patch.foreach_cell(CGdata, CELL_LAMBDA(const CellIndex& iCell_CGdata)
  //     {
  //       auto cell_size = patch.getCellSize(iCell_CGdata);
  //       real_t r = matprod(CGdata, Uin, iCell_CGdata, CG_PHI, cell_size[IX], cell_size[IY], cell_size[IZ]) - b(Uin, iCell_CGdata, gravity_constant);
  //       Kokkos::atomic_add( &Rres(), r*r );
        
  //     });
  //   });
      
  //   std::cout << "Rres : " << Rres() << std::endl;
  //   assert( Rres() < eps*eps );
  // }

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
        real_t phy_C = CGdata.at(iCell_CGdata, CG_PHI);
        Uout.at(iCell_Uout, IGPHI) = phy_C;
        CellIndex::offset_t off_L = {}; off_L[dir] = -1;
        CellIndex::offset_t off_R = {}; off_R[dir] = +1;
        CellIndex iCell_L = iCell_CGdata.getNeighbor_ghost(off_L, Uin);
        CellIndex iCell_R = iCell_CGdata.getNeighbor_ghost(off_R, Uin);
        real_t phy_L = get_value( CGdata, iCell_L, CG_PHI );
        real_t phy_R = get_value( CGdata, iCell_R, CG_PHI );

        // If neighbor is bigger h (which was dx_small) becomes ( dx_small/2 + dx_big/2 = 3/2*dx_small )
        real_t hl = size[dir];
        if( iCell_L.level_diff()==1 ) hl *= 1.5;
        real_t hr = size[dir];
        if( iCell_R.level_diff()==1 ) hr *= 1.5;
        
        real_t dphy_L = (phy_L - phy_C)/hl;
        real_t dphy_R = (phy_C - phy_R)/hr;

        Uout.at(iCell_Uout, (VarIndex)(IGX+dir)) = (dphy_L + dphy_R)/2; 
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
