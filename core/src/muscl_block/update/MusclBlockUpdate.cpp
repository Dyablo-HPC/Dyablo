#include "MusclBlockUpdate.h"

#include "muscl_block/utils_block.h"
#include "utils/monitoring/Timers.h"

#include "muscl_block/foreach_cell/AMRBlockForeachCell.h"
#include "shared/utils_hydro.h"
#include "shared/RiemannSolvers.h"

namespace dyablo { 
namespace muscl_block {

struct MusclBlockUpdate::Data{
  const ConfigMap& configMap;
  const HydroParams& params;  
  const LightOctree& lmesh;
  const id2index_t& fm;
 
  uint32_t bx, by, bz; 
  real_t xmin, ymin, zmin;
  real_t xmax, ymax, zmax;  
  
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
    params.xmin, params.ymin, params.zmin,
    params.xmax, params.ymax, params.zmax,
    timers})
{}

MusclBlockUpdate::~MusclBlockUpdate()
{}

namespace{

using ForeachCell = AMRBlockForeachCell;
using PatchArray = typename AMRBlockForeachCell::CellArray;
using CellIndex = typename AMRBlockForeachCell::CellIndex;

HydroState3d getHydroState( const PatchArray& U, const CellIndex& iCell )
{
  HydroState3d res;
  res[ID] = U.at(iCell, ID);
  res[IP] = U.at(iCell, IP);
  res[IU] = U.at(iCell, IU);
  res[IV] = U.at(iCell, IV);
  res[IW] = U.at(iCell, IW);
  return res;
}

void setHydroState( const PatchArray& U, const CellIndex& iCell, const HydroState3d& state )
{
  U.at(iCell, ID) = state[ID];
  U.at(iCell, IP) = state[IP];
  U.at(iCell, IU) = state[IU];
  U.at(iCell, IV) = state[IV];
  U.at(iCell, IW) = state[IW];
}

void copyGhostBlockCellData(const PatchArray& Uin, const CellIndex& iCell_Ugroup,
                            const ForeachCell::Patch& patch, 
                            real_t xmin, real_t ymin, real_t zmin, 
                            real_t xmax, real_t ymax, real_t zmax, 
                            BoundaryConditionType xbound, BoundaryConditionType ybound, BoundaryConditionType zbound, 
                            const PatchArray& Ugroup)
{
  CellIndex iCell_Uin = Uin.convert_index(iCell_Ugroup);
  int revert_x = 1, revert_y = 1, revert_z = 1;
  if( iCell_Uin.is_boundary() )
  {
    auto cell_center = patch.getCellCenter(iCell_Ugroup);
    auto cell_size = patch.getCellSize(iCell_Ugroup);
    CellIndex::offset_t boundary_offset{};
    if( cell_center[IX] < xmin )
        boundary_offset[IX] = std::floor((cell_center[IX]-xmin)/cell_size[IX]);
    else if( cell_center[IX] > xmax )
        boundary_offset[IX] = std::ceil((cell_center[IX]-xmax)/cell_size[IX]);                
    if( cell_center[IY] < ymin )
        boundary_offset[IY] = std::floor((cell_center[IY]-ymin)/cell_size[IY]);
    else if( cell_center[IY] > ymax )
        boundary_offset[IY] = std::ceil((cell_center[IY]-ymax)/cell_size[IY]);                
    if( cell_center[IZ] < zmin )
        boundary_offset[IZ] = std::floor((cell_center[IZ]-zmin)/cell_size[IZ]);
    else if( cell_center[IZ] > zmax )
        boundary_offset[IZ] = std::ceil((cell_center[IZ]-zmax)/cell_size[IZ]);

    CellIndex iCell_Ugroup_inside = iCell_Ugroup.getNeighbor_local({ -boundary_offset[IX], -boundary_offset[IY], -boundary_offset[IZ] });

    CellIndex::offset_t offset_bc{};
    if( xbound == BC_PERIODIC   ) offset_bc[IX] = boundary_offset[IX];
    if( xbound == BC_REFLECTING ) { offset_bc[IX] = -boundary_offset[IX]; revert_x = -1; }
    if( xbound == BC_ABSORBING  ) offset_bc[IX] = 0;
    if( ybound == BC_PERIODIC   ) offset_bc[IY] = boundary_offset[IY];
    if( ybound == BC_REFLECTING ) { offset_bc[IY] = -boundary_offset[IY]; revert_y = -1; }
    if( ybound == BC_ABSORBING  ) offset_bc[IY] = 0;
    if( zbound == BC_PERIODIC   ) offset_bc[IZ] = boundary_offset[IZ];
    if( zbound == BC_REFLECTING ) { offset_bc[IZ] = -boundary_offset[IZ]; revert_z = -1; }
    if( zbound == BC_ABSORBING  ) offset_bc[IZ] = 0;

    iCell_Ugroup_inside = iCell_Ugroup_inside.getNeighbor_local(offset_bc);

    iCell_Uin = Uin.convert_index( iCell_Ugroup_inside );

    assert( !iCell_Uin.is_boundary() );
  }

  assert( iCell_Uin.is_valid() );
  if( iCell_Uin.level_diff() >= 0 ) 
  {
    // Neighbor is bigger or same size : copy the only neighbor cell
    HydroState3d u = getHydroState( Uin, iCell_Uin );
    setHydroState( Ugroup, iCell_Ugroup, u );
  }
  else if( iCell_Uin.level_diff() == -1 ) 
  {
    // Neighbor is smaller : get mean of siblings
    int nbCells = 8;
    HydroState3d u {0,0,0,0,0};
    for( int8_t dk=0; dk<=1; dk++ )
    for( int8_t dj=0; dj<=1; dj++ )
    for( int8_t di=0; di<=1; di++ )
    {
        CellIndex iCell_ghost = iCell_Uin.getNeighbor_local({di,dj,dk});
        u[ID] += Uin.at(iCell_ghost, ID)/nbCells;
        u[IP] += Uin.at(iCell_ghost, IP)/nbCells;
        u[IU] += Uin.at(iCell_ghost, IU)/nbCells;
        u[IV] += Uin.at(iCell_ghost, IV)/nbCells;
        u[IW] += Uin.at(iCell_ghost, IW)/nbCells;
    }
    setHydroState( Ugroup, iCell_Ugroup, u );
  }
  else assert(false); // Should not happen

  Ugroup.at(iCell_Ugroup, IU) *= revert_x;
  Ugroup.at(iCell_Ugroup, IV) *= revert_y;
  Ugroup.at(iCell_Ugroup, IW) *= revert_z;
}

void compute_primitives(const HydroParams& params, const PatchArray& Ugroup, const CellIndex& iCell_Ugroup, const PatchArray& Qgroup)
{
  HydroState3d uLoc = getHydroState( Ugroup, iCell_Ugroup );
      
  // get primitive variables in current cell
  HydroState3d qLoc;
  real_t c = 0.0;
  computePrimitives(uLoc, &c, qLoc, params);

  setHydroState( Qgroup, iCell_Ugroup, qLoc );
}

/// Compute slope for one cell (q_) in one direction
KOKKOS_INLINE_FUNCTION
HydroState3d compute_slope( const HydroState3d& qMinus_, 
                            const HydroState3d& q_, 
                            const HydroState3d& qPlus_, 
                            int slope_type)
{
  assert(slope_type == 1 || slope_type == 2);

  HydroState3d dq_ = {};

  for(VarIndex ivar : {ID,IP,IU,IV,IW})
  {
    const real_t& q = q_[ivar];
    const real_t& qPlus = qPlus_[ivar];
    const real_t& qMinus = qMinus_[ivar];
    real_t& dq = dq_[ivar];

    // slopes in first coordinate direction
    const real_t dlft = slope_type * (q - qMinus);
    const real_t drgt = slope_type * (qPlus - q);
    const real_t dcen = HALF_F * (qPlus - qMinus);
    const real_t dsgn = (dcen >= ZERO_F) ? ONE_F : -ONE_F;
    if( std::isnan(dlft) or std::isnan(drgt)  ) return {std::nan("")};
    const real_t slop = fmin(FABS(dlft), FABS(drgt));
    real_t dlim = slop;
    if ((dlft * drgt) <= ZERO_F)
      dlim = ZERO_F;
    dq = dsgn * fmin(dlim, FABS(dcen));
  }

  return dq_;
}

KOKKOS_INLINE_FUNCTION
HydroState3d compute_source(  const HydroState3d& q,
                              const HydroState3d& slopeX,
                              const HydroState3d& slopeY,
                              const HydroState3d& slopeZ,
                              real_t dtdx, real_t dtdy, real_t dtdz,
                              real_t gamma )
{
  // retrieve primitive variables in current quadrant
  const real_t r = q[ID];
  const real_t p = q[IP];
  const real_t u = q[IU];
  const real_t v = q[IV];
  const real_t w = q[IW];

  // retrieve variations = dx * slopes
  const real_t drx = slopeX[ID] * 0.5;
  const real_t dpx = slopeX[IP] * 0.5;
  const real_t dux = slopeX[IU] * 0.5;
  const real_t dvx = slopeX[IV] * 0.5;
  const real_t dwx = slopeX[IW] * 0.5;    
  const real_t dry = slopeY[ID] * 0.5;
  const real_t dpy = slopeY[IP] * 0.5;
  const real_t duy = slopeY[IU] * 0.5;
  const real_t dvy = slopeY[IV] * 0.5;
  const real_t dwy = slopeY[IW] * 0.5;    
  const real_t drz = slopeZ[ID] * 0.5;
  const real_t dpz = slopeZ[IP] * 0.5;
  const real_t duz = slopeZ[IU] * 0.5;
  const real_t dvz = slopeZ[IV] * 0.5;
  const real_t dwz = slopeZ[IW] * 0.5;

  HydroState3d source;
  source[ID] = r + (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy + (-w * drz - dwz * r) * dtdz;
  source[IU] = u + (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy + (-w * duz) * dtdz;
  source[IV] = v + (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy + (-w * dvz) * dtdz;
  source[IW] = w + (-u * dwx) * dtdx + (-v * dwy) * dtdy + (-w * dwz - dpz / r) * dtdz;
  source[IP] = p + (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy + (-w * dpz - dwz * gamma * p) * dtdz;
  return source;
}

void compute_slopes( const PatchArray& Qgroup, const CellIndex& iCell_Sources, int slope_type, real_t gamma, real_t dx, real_t dy, real_t dz, real_t dt,
                     const PatchArray& Sources, const PatchArray& SlopesX, const PatchArray& SlopesY, const PatchArray& SlopesZ)
{
  using o_t = typename CellIndex::offset_t;

  HydroState3d sx, sy, sz;

  CellIndex ib = Qgroup.convert_index(iCell_Sources);
  HydroState3d qc = getHydroState( Qgroup, ib );

  {
    // neighbor along x axis
    HydroState3d qm = getHydroState( Qgroup, ib + o_t{-1, 0, 0});
    HydroState3d qp = getHydroState( Qgroup, ib + o_t{ 1, 0, 0});     

    sx = compute_slope(qm, qc, qp, slope_type);
    CellIndex iCell_x = SlopesX.convert_index(iCell_Sources);
    if(iCell_x.is_valid())
    {
      setHydroState(SlopesX, iCell_x, sx);
    }
  }

  {
    // neighbor along y axis
    HydroState3d qm = getHydroState( Qgroup, ib + o_t{ 0,-1, 0});
    HydroState3d qp = getHydroState( Qgroup, ib + o_t{ 0, 1, 0});       

    sy = compute_slope(qm, qc, qp, slope_type);

    CellIndex iCell_y = SlopesY.convert_index(iCell_Sources);
    if(iCell_y.is_valid())
    {
      setHydroState(SlopesY, iCell_y, sy);
    }
  }

  {      
    // neighbor along z axis
    HydroState3d qm = getHydroState( Qgroup, ib + o_t{ 0, 0,-1});
    HydroState3d qp = getHydroState( Qgroup, ib + o_t{ 0, 0, 1});       

    sz = compute_slope(qm, qc, qp, slope_type);

    CellIndex iCell_z = SlopesZ.convert_index(iCell_Sources);
    if(iCell_z.is_valid())
    {
      setHydroState(SlopesZ, iCell_z, sz);
    }
  }

  {
    HydroState3d source = compute_source(qc, sx, sy, sz, dt/dx, dt/dy, dt/dz, gamma);
    setHydroState(Sources, iCell_Sources, source);
  }
}

KOKKOS_INLINE_FUNCTION
HydroState3d reconstruct_state( const HydroState3d& source, 
                                const HydroState3d& slope,
                                real_t sign, real_t smallr )
{
  HydroState3d res;

  res[ID] = source[ID] + sign * slope[ID] * 0.5;
  res[IP] = source[IP] + sign * slope[IP] * 0.5;
  res[IU] = source[IU] + sign * slope[IU] * 0.5;
  res[IV] = source[IV] + sign * slope[IV] * 0.5;
  res[IW] = source[IW] + sign * slope[IW] * 0.5;

  res[ID] = fmax(smallr, res[ID]);

  return res;
}

/// Reconstruct state and apply Riemann solver at the interface between cell L and R
KOKKOS_INLINE_FUNCTION
HydroState3d compute_flux( const HydroState3d& sourceL, const HydroState3d& sourceR, 
                           const HydroState3d& slopeL, const HydroState3d& slopeR,
                           ComponentIndex3D dir, real_t smallr, const HydroParams& params )
{
  HydroState3d qL = reconstruct_state( sourceL, slopeL, 1, smallr );
  HydroState3d qR = reconstruct_state( sourceR, slopeR, -1, smallr );

  VarIndex swap_component = (dir==IX) ? IU : (dir==IY) ? IV : IW;

  // riemann solver along Y or Z direction requires to 
  // swap velocity components
  swap(qL[IU], qL[swap_component]);
  swap(qR[IU], qR[swap_component]);

  // step 4 : compute flux (Riemann solver)
  HydroState3d flux = riemann_hydro(qL, qR, params);

  swap(flux[IU], flux[swap_component]);

  return flux;
}

/**
 * Compute both fluxes (using Riemann solver) in a direction for one cell and update U2
 * @note this version is non-conservative because non-conforming interfaces are not taken into account
 **/
KOKKOS_INLINE_FUNCTION
void compute_fluxes(ComponentIndex3D dir, 
                    const CellIndex& iCell_Uout, 
                    const PatchArray& Slopes,
                    const PatchArray& Source,
                    const HydroParams& params,
                    real_t smallr,
                    real_t dtddir,
                    const PatchArray& Uout
                    )
{
  typename CellIndex::offset_t offsetm = {};
  typename CellIndex::offset_t offsetp = {};
  offsetm[dir] = -1;
  offsetp[dir] = 1;
  CellIndex iCell_Source_C = Source.convert_index(iCell_Uout);
  CellIndex iCell_Source_L = iCell_Source_C + offsetm;
  CellIndex iCell_Source_R = iCell_Source_C + offsetp;

  HydroState3d sourceL = getHydroState( Source, iCell_Source_L );
  HydroState3d sourceC = getHydroState( Source, iCell_Source_C );
  HydroState3d sourceR = getHydroState( Source, iCell_Source_R );
  HydroState3d slopeL  = getHydroState( Slopes, iCell_Source_L );
  HydroState3d slopeC  = getHydroState( Slopes, iCell_Source_C );
  HydroState3d slopeR  = getHydroState( Slopes, iCell_Source_R );

  HydroState3d fluxL = compute_flux( sourceL, sourceC, slopeL, slopeC, dir, smallr, params );
  HydroState3d fluxR = compute_flux( sourceC, sourceR, slopeC, slopeR, dir, smallr, params );

  for(VarIndex ivar : {ID,IP,IU,IV,IW})
  {
    Uout.at(iCell_Uout, ivar) += (fluxL[ivar] - fluxR[ivar]) * dtddir;
  }
}

} // namespace

void MusclBlockUpdate::update(
    DataArrayBlock U_, DataArrayBlock Ughost_,
    DataArrayBlock Uout_, 
    real_t dt)
{
  
  const ConfigMap& configMap = pdata->configMap;
  const HydroParams& params = pdata->params;  
  const int slope_type = params.settings.slope_type;
  const real_t gamma = params.settings.gamma0;
  const double smallr = params.settings.smallr;
  const LightOctree& lmesh = pdata->lmesh;
  const id2index_t& fm = pdata->fm;

  uint32_t bx = pdata->bx, by = pdata->by, bz = pdata->bz;
  real_t xmin = pdata->xmin, ymin = pdata->ymin, zmin = pdata->zmin;
  real_t xmax = pdata->xmax, ymax = pdata->ymax, zmax = pdata->zmax;
  BoundaryConditionType xbound = params.boundary_type_xmin;
  BoundaryConditionType ybound = params.boundary_type_ymin;
  BoundaryConditionType zbound = params.boundary_type_zmin;

  Timers& timers = pdata->timers; 

  ForeachCell foreach_cell({
    lmesh, 
    bx, by, bz, 
    (xmax - xmin)/bx, (ymax - ymin)/by, (zmax - zmin)/bz
  });

  // Create abstract PatchArray to access global array from raw DataArrayBlock
  PatchArray Uin =  foreach_cell.get_patch_array(U_, Ughost_, lmesh, fm);
  PatchArray Uout = foreach_cell.get_patch_array(Uout_, 0, 0, 0, fm);

  // Create abstract temporary ghosted arrays for patches 
  PatchArray Ugroup = foreach_cell.allocate_patch_tmp("Ugroup", 2, 2, 2, fm, 5);
  PatchArray Qgroup = foreach_cell.allocate_patch_tmp("Qgroup", 2, 2, 2, fm, 5);
  PatchArray SlopesX = foreach_cell.allocate_patch_tmp("SlopesX", 1, 0, 0, fm, 5);
  PatchArray SlopesY = foreach_cell.allocate_patch_tmp("SlopesY", 0, 1, 0, fm, 5);
  PatchArray SlopesZ = foreach_cell.allocate_patch_tmp("SlopesZ", 0, 0, 1, fm, 5);
  PatchArray Sources = foreach_cell.allocate_patch_tmp("Sources", 1, 1, 1, fm, 5);

  timers.get("MusclBlockUpdate").start();

  // Iterate over patches
  foreach_cell.foreach_patch( "MusclBlockUpdate::update",
    KOKKOS_LAMBDA( const ForeachCell::Patch& patch )
  {
    // Copy non ghosted array Uin into temporary ghosted Ugroup with two ghosts
    patch.foreach_cell(Ugroup, [&](const CellIndex& iCell_Ugroup)
    {
      copyGhostBlockCellData(
        Uin, iCell_Ugroup, 
        patch, 
        xmin, ymin, zmin, 
        xmax, ymax, zmax, 
        xbound, ybound, zbound,
        Ugroup);
    });

    patch.foreach_cell(Ugroup, [&](const CellIndex& iCell_Ugroup)
    { 
      compute_primitives(params, Ugroup, iCell_Ugroup, Qgroup);
    });

    patch.foreach_cell(Sources, [&](const CellIndex& iCell_Sources)
    { 
      auto size = patch.getCellSize(iCell_Sources);
      compute_slopes(
        Qgroup, iCell_Sources, slope_type, gamma, size[IX], size[IY], size[IZ], dt,
        Sources, SlopesX, SlopesY, SlopesZ
      );
    });
    
    patch.foreach_cell( Uout, [&](const CellIndex& iCell_Uout)
    {
      auto size = patch.getCellSize(iCell_Uout);
      HydroState3d u0 = getHydroState( Uin, iCell_Uout );
      setHydroState( Uout, iCell_Uout, u0);
      compute_fluxes(IX, iCell_Uout, SlopesX, Sources, params, smallr, dt/size[IX], Uout);
      compute_fluxes(IY, iCell_Uout, SlopesY, Sources, params, smallr, dt/size[IY], Uout);
      compute_fluxes(IZ, iCell_Uout, SlopesZ, Sources, params, smallr, dt/size[IZ], Uout);
    });
  });

  timers.get("MusclBlockUpdate").stop();

}

}// namespace dyablo
}// namespace muscl_block