#include "muscl_block/update/MusclBlockUpdate_raw_tmpflux.h"

#include "muscl_block/utils_block.h"
#include "muscl_block/CopyInnerBlockCellData.h"
#include "muscl_block/CopyGhostBlockCellData.h"
#include "muscl_block/ConvertToPrimitivesHydroFunctor.h"

#include "utils/monitoring/Timers.h"
#include "shared/RiemannSolvers.h"

namespace dyablo { 
namespace muscl_block {

struct MusclBlockUpdate_raw_tmpflux::Data{
  const ConfigMap& configMap;
  const HydroParams& params;  
  AMRmesh& pmesh;
  const id2index_t fm;
  uint32_t nbOctsPerGroup;  
  uint32_t bx, by, bz;    
  
  Timers& timers;  
};

MusclBlockUpdate_raw_tmpflux::MusclBlockUpdate_raw_tmpflux(
  const ConfigMap& configMap,
  const HydroParams& params, 
  AMRmesh& pmesh,
  const id2index_t& fm,
  uint32_t bx, uint32_t by, uint32_t bz,
  Timers& timers )
 : pdata(new Data
    {configMap, 
    params, 
    pmesh, 
    fm,
    pmesh.getNumOctants(),
    bx, by, bz,
    timers})
{
  pdata->nbOctsPerGroup = std::min( 
      pmesh.getNumOctants(), 
      (uint32_t)configMap.getInteger("amr","nbOctsPerGroup",pmesh.getNumOctants()));

}

MusclBlockUpdate_raw_tmpflux::~MusclBlockUpdate_raw_tmpflux()
{}

namespace{

template< int ndim >
KOKKOS_INLINE_FUNCTION
HydroState3d getHydroState( const DataArrayBlock& U, const id2index_t& fm, uint32_t iCell, uint32_t iOct )
{
  HydroState3d res;
  res[ID] = U(iCell, fm[ID], iOct);
  res[IP] = U(iCell, fm[IP], iOct);
  res[IU] = U(iCell, fm[IU], iOct);
  res[IV] = U(iCell, fm[IV], iOct);
  if(ndim==3) res[IW] = U(iCell, fm[IW], iOct);
  return res;
}

template< int ndim >
KOKKOS_INLINE_FUNCTION
void setHydroState( const DataArrayBlock& U, const id2index_t& fm, uint32_t iCell, uint32_t iOct, const HydroState3d& state )
{
  U(iCell, fm[ID], iOct) = state[ID];
  U(iCell, fm[IP], iOct) = state[IP];
  U(iCell, fm[IU], iOct) = state[IU];
  U(iCell, fm[IV], iOct) = state[IV];
  if(ndim==3) U(iCell, fm[IW], iOct) = state[IW];
}

/// Compute slope for one cell (q_) in one direction
template< int ndim >
KOKKOS_INLINE_FUNCTION
HydroState3d compute_slope( const HydroState3d& qMinus_, 
                            const HydroState3d& q_, 
                            const HydroState3d& qPlus_, 
                            int slope_type)
{
  assert(slope_type == 1 || slope_type == 2);

  HydroState3d dq_ = {};
  auto compute_slope_var = [&](VarIndex ivar)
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
    if( std::isnan(dlft) or std::isnan(drgt)  )
    {
      dq_[ivar] = std::nan("");
      return;
    }
    const real_t slop = fmin(FABS(dlft), FABS(drgt));
    real_t dlim = slop;
    if ((dlft * drgt) <= ZERO_F)
      dlim = ZERO_F;
    dq = dsgn * fmin(dlim, FABS(dcen));
  };

  compute_slope_var(ID);
  compute_slope_var(IP);
  compute_slope_var(IU);
  compute_slope_var(IV);
  if(ndim==3) compute_slope_var(IW);

  return dq_;
}

template< int ndim >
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
  if( ndim == 3 )
  {
    source[ID] = r + (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy + (-w * drz - dwz * r) * dtdz;
    source[IU] = u + (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy + (-w * duz) * dtdz;
    source[IV] = v + (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy + (-w * dvz) * dtdz;
    source[IW] = w + (-u * dwx) * dtdx + (-v * dwy) * dtdy + (-w * dwz - dpz / r) * dtdz;
    source[IP] = p + (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy + (-w * dpz - dwz * gamma * p) * dtdz;
  }
  else
  {
    source[ID] = r + (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy;
    source[IU] = u + (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy;
    source[IV] = v + (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy;
    source[IP] = p + (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy;
  }
  return source;
}

void compute_slopes(
  const MusclBlockUpdate_raw_tmpflux::Data& data,
  const DataArrayBlock& Qgroup,
  const DataArrayBlock& Sources,
  const DataArrayBlock& SlopesX,
  const DataArrayBlock& SlopesY,
  const DataArrayBlock& SlopesZ,
   uint32_t nbOctsInGroup, uint32_t group_begin, real_t dt)
{
  constexpr int ndim = 3 ;

  const HydroParams& params = data.params;
  const id2index_t& fm = data.fm;
  uint32_t bx = data.bx, by = data.by, bz = data.bz;
  real_t gamma = params.settings.gamma0;

  int slope_type = params.settings.slope_type;

  int bx1 = bx+2;
  int by1 = by+2;
  int bz1 = bz+2;
  uint32_t nbCellsPerBlock = bx1*by1*bz1;
  uint32_t bx_g = bx+4;
  uint32_t by_g = by+4;
  //uint32_t bz_g = bz+4;

  real_t Lx = params.xmax - params.xmin;
  real_t Ly = params.ymax - params.ymin;
  real_t Lz = params.zmax - params.zmin;
  const LightOctree& lmesh = data.pmesh.getLightOctree();

  Kokkos::parallel_for( "Godunov::compute_slopes",
    nbOctsInGroup*nbCellsPerBlock,
    KOKKOS_LAMBDA(uint32_t index)
  {
    // convert index to coordinates in ghosted block (minus 1 !)
    //index = i + bx1 * j + bx1 * by1 * k
    uint32_t iOct_local = index/nbCellsPerBlock;
    index = index%nbCellsPerBlock;
    const int k = index / (bx1*by1);
    const int j = (index - k*bx1*by1 )/ bx1;
    const int i = index - j * bx1 - k*bx1*by1 ;

    const uint32_t ib = (i + 1) + bx_g * (j + 1) + by_g * bx_g  *( k + 1 );

    uint32_t iOct = group_begin + iOct_local;

    // compute dx / dy
    const real_t dx = lmesh.getSize({iOct,false}) * Lx / bx;
    const real_t dy = lmesh.getSize({iOct,false}) * Ly / by;
    const real_t dz = lmesh.getSize({iOct,false}) * Lz / bz;

    HydroState3d sx{}, sy{}, sz{};
    HydroState3d qc = getHydroState<ndim>( Qgroup, fm, ib, iOct_local );

    {
      // neighbor along x axis
      uint32_t ibp1 = ib + 1;
      uint32_t ibm1 = ib - 1;

      HydroState3d qm = getHydroState<ndim>( Qgroup, fm, ibm1, iOct_local);
      HydroState3d qp = getHydroState<ndim>( Qgroup, fm, ibp1, iOct_local); 
      sx = compute_slope<ndim>(qm, qc, qp, slope_type);

      if( /*i>=0 && i<bx1 && */ j>=1 && j<(by1-1) && k>=1 && k<(bz1-1) )
      {
        // SlopesX of size bx1*by*bz
        uint32_t index_s = i + (j-1)*bx1 + (k-1)*bx1*by;
        setHydroState<ndim>(SlopesX, fm, index_s, iOct_local, sx);
      }
    }

    {
      // neighbor along y axis
      uint32_t ibp1 = ib + bx_g;
      uint32_t ibm1 = ib - bx_g;

      HydroState3d qm = getHydroState<ndim>( Qgroup, fm, ibm1, iOct_local);
      HydroState3d qp = getHydroState<ndim>( Qgroup, fm, ibp1, iOct_local); 

      sy = compute_slope<ndim>(qm, qc, qp, slope_type);

      if( i>=1 && i<(bx1-1) /*&& j>=1 && j<by1*/&& k>=1 && k<(bz1-1) )
      {
        // SlopesY of size bx*by1*bz
        uint32_t index_s = (i-1) + j*bx + (k-1)*bx*by1;
        setHydroState<ndim>(SlopesY, fm, index_s, iOct_local, sy);
      }
    }

    {
      // neighbor along z axis
      uint32_t ibp1 = ib + bx_g*by_g;
      uint32_t ibm1 = ib - bx_g*by_g;

      HydroState3d qm = getHydroState<ndim>( Qgroup, fm, ibm1, iOct_local);
      HydroState3d qp = getHydroState<ndim>( Qgroup, fm, ibp1, iOct_local); 

      sz = compute_slope<ndim>(qm, qc, qp, slope_type);

      if( i>=1 && i<(bx1-1) && j>=1 && j<(by1-1) /*&& k>=0 && k<bz1*/ )
      {
        // SlopesY of size bx*by*bz1
        uint32_t index_s = (i-1) + (j-1)*bx + k*bx*by;
        setHydroState<ndim>(SlopesZ, fm, index_s, iOct_local, sz);
      }
    }

    {
      HydroState3d source = compute_source<ndim>(qc, sx, sy, sz, dt/dx, dt/dy, dt/dz, gamma);
      setHydroState<ndim>(Sources, fm, index, iOct_local, source);
    }
  });
}

KOKKOS_INLINE_FUNCTION
HydroState3d get_hydrostate(
        const DataArrayBlock& Xgroup, const id2index_t& fm,
        uint32_t index, uint32_t iOct_local)
{
  HydroState3d q;

  q[ID] = Xgroup(index, fm[ID], iOct_local);
  q[IP] = Xgroup(index, fm[IP], iOct_local);
  q[IU] = Xgroup(index, fm[IU], iOct_local);
  q[IV] = Xgroup(index, fm[IV], iOct_local);
  q[IW] = Xgroup(index, fm[IW], iOct_local);

  return q;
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

template< int ndim >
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
  HydroState3d flux;
  if( ndim == 3 )
    flux = riemann_hydro(qL, qR, params);
  else
  {
    auto copy_state = [](auto& to, const auto& from){
      to[ID] = from[ID];
      to[IP] = from[IP];
      to[IU] = from[IU];
      to[IV] = from[IV];
    };
    HydroState2d qL_2d, qR_2d;
    copy_state(qL_2d, qL);
    copy_state(qR_2d, qR);
    HydroState2d flux_2d = riemann_hydro(qL_2d, qR_2d, params);
    copy_state(flux, flux_2d);    
  }

  swap(flux[IU], flux[swap_component]);

  return flux;
}

/**
 * Compute both fluxes (using Riemann solver) in a direction for one cell and update U2
 * @note this version is non-conservative because non-conforming interfaces are not taken into account
 **/
template< int ndim >
KOKKOS_INLINE_FUNCTION
void set_flux(ComponentIndex3D dir, 
                    const id2index_t& fm, 
                    uint32_t bx, uint32_t by, uint32_t bz, 
                    uint32_t iCell_Uout, uint32_t iOct,
                    const DataArrayBlock& Slopes,
                    const DataArrayBlock& Source,
                    const DataArrayBlock& Flux,
                    const HydroParams& params,
                    real_t smallr,
                    real_t dtddir
                    )
{


  Kokkos::Array<int,3> offsetm = {0,0,0};
  Kokkos::Array<int,3> offsetp = {0,0,0};
  offsetm[dir] = -1;
  offsetp[dir] = 1;

  uint32_t bxf = bx+1;
  uint32_t byf = by+1;
  //uint32_t bzf = bz+1;
  
  const uint32_t k = iCell_Uout / (bxf*byf);
  const uint32_t j = (iCell_Uout - k*bxf*byf) / bxf;
  const uint32_t i = iCell_Uout - k*bxf*byf - j*bxf;

  uint32_t nbOctsPerGroup = Source.extent(2);
  uint32_t iOct_local = iOct%nbOctsPerGroup;

  // out of Flux domain : skip
  if( i >= bx+offsetp[IX] || j >= by+offsetp[IY] || k >= bz+offsetp[IZ]   )
    return;

  auto get_index = [&]( uint32_t i, uint32_t j, uint32_t k, int gx, int gy, int gz )
  {
    return (i+gx) + (j+gy)*(bx+2*gx) + (k+gz)*(bx+2*gx)*(by+2*gy);
  };

  uint32_t iCell_Source_C = get_index(i            , j            , k            ,1,1,1);
  uint32_t iCell_Source_L = get_index(i+offsetm[IX], j+offsetm[IY], k+offsetm[IZ],1,1,1);
  uint32_t iCell_Slope_C = get_index(i            , j             , k           , offsetp[IX], offsetp[IY], offsetp[IZ]);
  uint32_t iCell_Slope_L = get_index(i+offsetm[IX], j+offsetm[IY], k+offsetm[IZ], offsetp[IX], offsetp[IY], offsetp[IZ]);

  HydroState3d sourceL = getHydroState<ndim>( Source, fm, iCell_Source_L, iOct_local );
  HydroState3d sourceC = getHydroState<ndim>( Source, fm, iCell_Source_C, iOct_local );
  HydroState3d slopeL  = getHydroState<ndim>( Slopes, fm, iCell_Slope_L, iOct_local );
  HydroState3d slopeC  = getHydroState<ndim>( Slopes, fm, iCell_Slope_C, iOct_local );

  HydroState3d fluxL = compute_flux<ndim>( sourceL, sourceC, slopeL, slopeC, dir, smallr, params );

  uint32_t iCell_Flux = iCell_Slope_C;
  setHydroState<ndim>( Flux, fm, iCell_Flux, iOct_local, fluxL );
}

template< int ndim >
KOKKOS_INLINE_FUNCTION
void update_dir(ComponentIndex3D dir, 
                    const id2index_t& fm, 
                    uint32_t bx, uint32_t by, uint32_t bz, 
                    uint32_t iCell_Uout, uint32_t iOct,
                    const DataArrayBlock& Flux,
                    real_t dtddir,
                    const DataArrayBlock& Uout
                    )
{
  Kokkos::Array<int,3> offsetp = {0,0,0};
  offsetp[dir] = 1;

  uint32_t nbOctsPerGroup = Flux.extent(2);
  uint32_t iOct_local = iOct%nbOctsPerGroup;
  
  const uint32_t k = iCell_Uout / (bx*by);
  const uint32_t j = (iCell_Uout - k*bx*by) / bx;
  const uint32_t i = iCell_Uout - k*bx*by - j*bx;

  auto get_index = [&]( uint32_t i, uint32_t j, uint32_t k, int gx, int gy, int gz )
  {
    return (i+gx) + (j+gy)*(bx+2*gx) + (k+gz)*(bx+2*gx)*(by+2*gy);
  };

  uint32_t iCell_Flux_L = get_index(i            , j             , k           , offsetp[IX], offsetp[IY], offsetp[IZ]);
  uint32_t iCell_Flux_R = get_index(i+offsetp[IX], j+offsetp[IY], k+offsetp[IZ], offsetp[IX], offsetp[IY], offsetp[IZ]);

  HydroState3d fluxL = getHydroState<ndim>( Flux, fm, iCell_Flux_L, iOct_local );
  HydroState3d fluxR = getHydroState<ndim>( Flux, fm, iCell_Flux_R, iOct_local );

  Uout(iCell_Uout, ID, iOct) += (fluxL[ID] - fluxR[ID]) * dtddir;
  Uout(iCell_Uout, IP, iOct) += (fluxL[IP] - fluxR[IP]) * dtddir;
  Uout(iCell_Uout, IU, iOct) += (fluxL[IU] - fluxR[IU]) * dtddir;
  Uout(iCell_Uout, IV, iOct) += (fluxL[IV] - fluxR[IV]) * dtddir;
  if(ndim==3) Uout(iCell_Uout, IW, iOct) += (fluxL[IW] - fluxR[IW]) * dtddir;
}

void compute_fluxes(
  const MusclBlockUpdate_raw_tmpflux::Data& data,
  const DataArrayBlock& Sources,
  const DataArrayBlock& SlopesX,
  const DataArrayBlock& SlopesY,
  const DataArrayBlock& SlopesZ,
  const DataArrayBlock& FluxX,
  const DataArrayBlock& FluxY,
  const DataArrayBlock& FluxZ,
  uint32_t nbOctsInGroup, uint32_t group_begin, real_t dt)
{
  constexpr int ndim = 3;

  const HydroParams& params = data.params;
  const LightOctree& lmesh = data.pmesh.getLightOctree();
  const id2index_t& fm = data.fm;
  uint32_t bx = data.bx, by = data.by, bz = data.bz;  

  assert(params.riemannSolverType == RIEMANN_HLLC);
  real_t gamma = params.settings.gamma0;
  real_t smallr = params.settings.smallr;
  real_t smallp = params.settings.smallp;
  real_t smallc = params.settings.smallc;
  real_t Lx = params.xmax - params.xmin;
  real_t Ly = params.ymax - params.ymin;
  real_t Lz = params.zmax - params.zmin;

  uint32_t bxf = bx+1;
  uint32_t byf = by+1;
  uint32_t bzf = bz+1;
  uint32_t nbCellsPerBlock = bxf*byf*bzf;

  Kokkos::parallel_for( "Godunov::compute_fluxes_and_update",
    nbOctsInGroup*nbCellsPerBlock,
    KOKKOS_LAMBDA(uint32_t index)
  {
    uint32_t iOct_local = index/nbCellsPerBlock;
    index = index%nbCellsPerBlock;

    uint32_t iOct = group_begin + iOct_local;

    // compute dx / dy
    const real_t dx = lmesh.getSize({iOct,false}) * Lx / bx;
    const real_t dy = lmesh.getSize({iOct,false}) * Ly / by;
    const real_t dz = lmesh.getSize({iOct,false}) * Lz / bz;

    set_flux<ndim>(IX, fm, bx, by, bz, index, iOct, SlopesX, Sources, FluxX, params, smallr, dt/dx);
    set_flux<ndim>(IY, fm, bx, by, bz, index, iOct, SlopesY, Sources, FluxY, params, smallr, dt/dy);
    if( ndim==3 ) set_flux<ndim>(IZ, fm, bx, by, bz, index, iOct, SlopesZ, Sources, FluxZ, params, smallr, dt/dz);
  });  
}

void update_Uout(
  const MusclBlockUpdate_raw_tmpflux::Data& data,
  const DataArrayBlock& Ugroup,
  const DataArrayBlock& FluxX,
  const DataArrayBlock& FluxY,
  const DataArrayBlock& FluxZ,
  const DataArrayBlock& Uout,
  uint32_t nbOctsInGroup, uint32_t group_begin, real_t dt)
{
  constexpr int ndim = 3;

  const HydroParams& params = data.params;
  const LightOctree& lmesh = data.pmesh.getLightOctree();
  const id2index_t& fm = data.fm;
  uint32_t bx = data.bx, by = data.by, bz = data.bz;  

  assert(params.riemannSolverType == RIEMANN_HLLC);
  real_t gamma = params.settings.gamma0;
  real_t smallr = params.settings.smallr;
  real_t smallp = params.settings.smallp;
  real_t smallc = params.settings.smallc;
  real_t Lx = params.xmax - params.xmin;
  real_t Ly = params.ymax - params.ymin;
  real_t Lz = params.zmax - params.zmin;

  uint32_t nbCellsPerBlock = bx*by*bz;
  uint32_t bx_g = bx+4;
  uint32_t by_g = by+4;
  //uint32_t bz_g = bz+4;

  Kokkos::parallel_for( "Godunov::compute_fluxes_and_update",
    nbOctsInGroup*nbCellsPerBlock,
    KOKKOS_LAMBDA(uint32_t index)
  {
    uint32_t iOct_local = index/nbCellsPerBlock;
    index = index%nbCellsPerBlock;
    const uint32_t k = index / (bx*by);
    const uint32_t j = (index - k*bx*by) / bx;
    const uint32_t i = index - k*bx*by - j*bx;

    uint32_t iOct = group_begin + iOct_local;

    // compute dx / dy
    const real_t dx = lmesh.getSize({iOct,false}) * Lx / bx;
    const real_t dy = lmesh.getSize({iOct,false}) * Ly / by;
    const real_t dz = lmesh.getSize({iOct,false}) * Lz / bz;

    // ig is position inside inner block of ghosted block
    const uint32_t ig = (i + 2) + bx_g * (j + 2) + bx_g * by_g * (k + 2);

    HydroState3d u0 = getHydroState<ndim>( Ugroup, fm, ig, iOct_local );
    setHydroState<ndim>( Uout, fm, index, iOct, u0);
    
    update_dir<ndim>(IX, fm, bx, by, bz, index, iOct, FluxX, dt/dx, Uout);
    update_dir<ndim>(IY, fm, bx, by, bz, index, iOct, FluxY, dt/dy, Uout);
    if( ndim==3 ) update_dir<ndim>(IZ, fm, bx, by, bz, index, iOct, FluxZ, dt/dz, Uout);
  });  
}

} // namespace

void MusclBlockUpdate_raw_tmpflux::update(DataArrayBlock U, DataArrayBlock Ughost,
                                     DataArrayBlock Uout, 
                                     real_t dt)
{
  
  const ConfigMap& configMap = pdata->configMap;
  const HydroParams& params = pdata->params;  
  const LightOctree& lmesh = pdata->pmesh.getLightOctree();
  const id2index_t& fm = pdata->fm;

  uint32_t nbOctsPerGroup = pdata->nbOctsPerGroup;  
  uint32_t bx = pdata->bx, by = pdata->by, bz = pdata->bz;  
  Timers& timers = pdata->timers; 

  uint32_t ghostWidth = 2;

  uint32_t nbOcts = lmesh.getNumOctants();
  uint32_t nbGroup = (nbOcts + nbOctsPerGroup - 1) / nbOctsPerGroup;
  
  uint32_t nbFields = U.extent(1);
  uint32_t bx_g = bx + 2*ghostWidth;
  uint32_t by_g = by + 2*ghostWidth;
  uint32_t bz_g = bz + 2*ghostWidth;
  uint32_t bx1 = bx + 2;
  uint32_t by1 = by + 2;
  uint32_t bz1 = bz + 2;
  DataArrayBlock Ugroup("Ugroup", bx_g*by_g*bz_g, nbFields, nbOctsPerGroup);
  DataArrayBlock Qgroup("Qgroup", bx_g*by_g*bz_g, nbFields, nbOctsPerGroup);
  DataArrayBlock Sources("Sources", bx1*by1*bz1, nbFields, nbOctsPerGroup);
  DataArrayBlock SlopesX("SlopesX", bx1*by *bz , nbFields, nbOctsPerGroup);
  DataArrayBlock SlopesY("SlopesY", bx *by1*bz , nbFields, nbOctsPerGroup);
  DataArrayBlock SlopesZ("SlopesZ", bx *by *bz1, nbFields, nbOctsPerGroup);
  DataArrayBlock FluxX("FluxX", bx1*by *bz , nbFields, nbOctsPerGroup);
  DataArrayBlock FluxY("FluxY", bx *by1*bz , nbFields, nbOctsPerGroup);
  DataArrayBlock FluxZ("FluxZ", bx *by *bz1, nbFields, nbOctsPerGroup);

  InterfaceFlags interface_flags(nbOctsPerGroup);

  for (uint32_t iGroup = 0; iGroup < nbGroup; ++iGroup) 
  {
    uint32_t nbOctsInGroup = std::min(nbOctsPerGroup, nbOcts-iGroup*nbOctsPerGroup);

    timers.get("block copy").start();

    // Copy data from U to Ugroup
    CopyInnerBlockCellDataFunctor::apply(configMap, params, fm,
                                       {bx,by,bz},
                                       ghostWidth,
                                       nbOcts,
                                       nbOctsPerGroup,
                                       U, Ugroup, 
                                       iGroup);
    CopyGhostBlockCellDataFunctor::apply(lmesh,
                                        configMap,
                                        params,
                                        fm,
                                        {bx,by,bz},
                                        ghostWidth,
                                        nbOctsPerGroup,
                                        U,
                                        Ughost,
                                        Ugroup, 
                                        iGroup,
                                        interface_flags);

    timers.get("block copy").stop();

    // start main computation
    timers.get("godunov").start();

    // convert conservative variable into primitives ones for the given group
    ConvertToPrimitivesHydroFunctor::apply(configMap,
                                         params, 
                                         fm,
                                         {bx,by,bz},
                                         ghostWidth,
                                         nbOcts,
                                         nbOctsPerGroup,
                                         iGroup,
                                         Ugroup, 
                                         Qgroup);

    // perform time integration :
    {
      compute_slopes( *pdata, 
        Qgroup, Sources, SlopesX, SlopesY, SlopesZ, 
        nbOctsInGroup, iGroup*nbOctsPerGroup, dt );
      compute_fluxes( *pdata, 
        Sources, SlopesX, SlopesY, SlopesZ, FluxX, FluxY, FluxZ, 
        nbOctsInGroup, iGroup*nbOctsPerGroup, dt );
      update_Uout( *pdata,
        Ugroup, FluxX, FluxY, FluxZ, Uout,
        nbOctsInGroup, iGroup*nbOctsPerGroup, dt );
    }

    timers.get("godunov").stop();
  }
}

}// namespace dyablo
}// namespace muscl_block

FACTORY_REGISTER( dyablo::muscl_block::MusclBlockUpdateFactory, dyablo::muscl_block::MusclBlockUpdate_raw_tmpflux, "MusclBlockUpdate_raw_tmpflux" );

