#pragma once

#include "shared/RiemannSolvers.h"

namespace dyablo {
namespace muscl_block {

/**
 * Generic algorithm for time integration (MUSCL Godunov 3D)
 * @tparam ForEachCell interface to iterate over cells (ex : AMRBlockForeachCell)
 *         that contains both a CellArray and CellIndex type to access cell data
 **/
template< typename ForEachCell >
class GenericGodunovUpdateFunctor{
  using CellArray = typename ForEachCell::CellArray;
  using CellIndex = typename ForEachCell::CellIndex;
  using PatchArray = typename ForEachCell::Patch::TmpArray;
public : 

  /**
   * Perform time integration (MUSCL Godunov 3D)
   * 
   * The algorithm contains one kernel with 3 steps (parallel loops on teams)
   *  - slopes computations
   *  - flux computations
   *  - update U2
   *
   * input data is Ugroup / Qgroup (containing ghosted block data)
   * result is written in U2 (non ghosted block data)
   *
   * We start by computing slopes (along X,Y,Z directions) and
   * store results in locally allocated array (in scratch memory).
   *
   * Then we compute fluxes (using Riemann solver) and perform
   * update directly in external array U2.
   * Loop through all cell (sub-)faces.
   **/ 
  static void godunov_unsplit_3d( const GenericGodunovUpdateFunctor& generic_godunov,
                                  ForEachCell& foreach_patch)
  {
    foreach_patch.reserve_scratch(1,0,0,5);
    foreach_patch.reserve_scratch(0,1,0,5);
    foreach_patch.reserve_scratch(0,0,1,5);
    foreach_patch.reserve_scratch(1,1,1,5);
    foreach_patch.reserve_scratch(1,0,0,5);
    foreach_patch.reserve_scratch(0,1,0,5);
    foreach_patch.reserve_scratch(0,0,1,5);

    foreach_patch.foreach_patch("godunov_unsplit_3d(patch)",
                                KOKKOS_LAMBDA(typename ForEachCell::Patch& patch)
    {
      int one_ghost = 1; //Need to compute slopes for 1st ghosts
      
      id2index_t fm = generic_godunov.Qgroup.get_fm();

      PatchArray SlopesX = patch.allocate_scratch(1,0,0,fm,5);
      PatchArray SlopesY = patch.allocate_scratch(0,1,0,fm,5);
      PatchArray SlopesZ = patch.allocate_scratch(0,0,1,fm,5);
      PatchArray Sources = patch.allocate_scratch(1,1,1,fm,5);
      PatchArray FluxX = patch.allocate_scratch(1,0,0,fm,5);
      PatchArray FluxY = patch.allocate_scratch(0,1,0,fm,5);
      PatchArray FluxZ = patch.allocate_scratch(0,0,1,fm,5);

      patch.foreach_cell( [&]( CellIndex iCell_tmp, CellIndex iCell_oneghost,
                               real_t dx, real_t dy, real_t dz )
      {
        generic_godunov.compute_slopes_3d(iCell_oneghost, iCell_tmp, dx, dy, dz, SlopesX, SlopesY, SlopesZ, Sources);
      }, one_ghost);

      patch.foreach_cell([&]( CellIndex iCell_tmp, CellIndex iCell_oneghost,
                                real_t dx, real_t dy, real_t dz )
      {
        generic_godunov.compute_fluxes(IX, iCell_tmp, SlopesX, Sources, FluxX);
        generic_godunov.compute_fluxes(IY, iCell_tmp, SlopesY, Sources, FluxY);
        generic_godunov.compute_fluxes(IZ, iCell_tmp, SlopesZ, Sources, FluxZ);
      }, one_ghost);

      patch.foreach_cell([&]( CellIndex iCell_tmp, CellIndex iCell_U,
                              real_t dx, real_t dy, real_t dz )
      {
        generic_godunov.update(iCell_U, iCell_tmp, dx, dy, dz, FluxX, FluxY, FluxZ);
      });
    });
  }

  GenericGodunovUpdateFunctor(  const HydroParams& params,
                                const CellArray& Ugroup,
                                const CellArray& U2,
                                const CellArray& Qgroup,
                                const InterfaceFlags& interface_flags,
                                real_t dt)
    : params(params),  
      Ugroup(Ugroup), 
      Qgroup(Qgroup), 
      U2(U2),
      interface_flags(interface_flags),
      dt(dt)
  {}

private:
  HydroParams params;
  CellArray Ugroup;
  CellArray Qgroup;
  CellArray U2;
  InterfaceFlags interface_flags;
  real_t dt;


  /**
   * Compute primitive variables slopes in 
   * every direction for every component of a cell
   * + source terms
   */
  KOKKOS_INLINE_FUNCTION
  void compute_slopes_3d(CellIndex iCell_oneghost, 
    CellIndex itmp,
    real_t dx, real_t dy, real_t dz,
    PatchArray& SlopesX,
    PatchArray& SlopesY,
    PatchArray& SlopesZ,
    PatchArray& Source
    ) const
  {
    using offset_t = typename CellIndex::offset_t;

    HydroState3d sx, sy, sz;

    CellIndex ib = Qgroup.convert_index(iCell_oneghost);
    HydroState3d qc = Qgroup.at(ib);

    {
      // neighbor along x axis
      CellIndex ibp1 = ib + offset_t{ 1, 0, 0};
      CellIndex ibm1 = ib + offset_t{-1, 0, 0};
      HydroState3d qm = Qgroup.at(ibm1);
      HydroState3d qp = Qgroup.at(ibp1);      

      sx = compute_slope(qm, qc, qp);
      CellIndex iCell_x = SlopesX.convert_index(itmp);
      if(iCell_x.is_valid())
      {
        SlopesX.set(iCell_x, sx);
      }
    }

    {
      // neighbor along y axis
      CellIndex ibp1 = ib + offset_t{0, 1, 0};
      CellIndex ibm1 = ib + offset_t{0,-1, 0};
      HydroState3d qm = Qgroup.at(ibm1);
      HydroState3d qp = Qgroup.at(ibp1);      

      sy = compute_slope(qm, qc, qp);

      CellIndex iCell_y = SlopesY.convert_index(itmp);
      if(iCell_y.is_valid())
      {
        SlopesY.set(iCell_y, sy);
      }
    }

    {      
      // neighbor along z axis
      CellIndex ibp1 = ib + offset_t{0,0, 1};
      CellIndex ibm1 = ib + offset_t{0,0,-1};
      HydroState3d qm = Qgroup.at(ibm1);
      HydroState3d qp = Qgroup.at(ibp1);      

      sz = compute_slope(qm, qc, qp);

      CellIndex iCell_z = SlopesZ.convert_index(itmp);
      if(iCell_z.is_valid())
      {
        SlopesZ.set(iCell_z, sz);
      }
    }

    {
      const real_t dtdx = dt / dx;
      const real_t dtdy = dt / dy;
      const real_t dtdz = dt / dz;
      HydroState3d source = compute_source(qc, sx, sy, sz, dtdx, dtdy, dtdz);
      Source.set(itmp, source);
    }
  }

  /**
   * Compute fluxes (using Riemann solver) and store the in tmp arrays
   * @note this version is non-conservative because non-conforming interfaces are not taken into account
   **/
  KOKKOS_INLINE_FUNCTION
  void compute_fluxes(ComponentIndex3D dir, CellIndex iCell_tmp, 
                      const PatchArray& Slopes,
                      const PatchArray& Source,
                      PatchArray& Flux
                      ) const
  {
    typename CellIndex::offset_t offset = {};
    offset[dir] = -1;

    CellIndex iCell_flux = Flux.convert_index(iCell_tmp);
    CellIndex iCell_source = Source.convert_index(iCell_tmp);
    CellIndex iCell_slopes = Slopes.convert_index(iCell_tmp);
    CellIndex iCell_source_n = iCell_source.getNeighbor(offset);
    CellIndex iCell_slopes_n = iCell_slopes.getNeighbor(offset);
    if( !iCell_flux.is_valid() || !iCell_source_n.is_valid() || !iCell_slopes_n.is_valid()) 
      return;

    HydroState3d sourceL = Source.at(iCell_source_n);
    HydroState3d sourceR = Source.at(iCell_source);
    HydroState3d slopeL = Slopes.at(iCell_slopes_n);
    HydroState3d slopeR = Slopes.at(iCell_slopes);

    HydroState3d flux = compute_flux( sourceL, sourceR, slopeL, slopeR, dir );

    Flux.set(iCell_flux, flux);
  }

  KOKKOS_INLINE_FUNCTION
  void update(CellIndex iCell_U, CellIndex iCell_tmp, 
                       real_t dx, real_t dy, real_t dz,
                       const PatchArray& FluxX,
                       const PatchArray& FluxY,
                       const PatchArray& FluxZ) const
  {
    using offset_t = typename CellIndex::offset_t;

    const real_t dtdx = dt / dx;
    const real_t dtdy = dt / dy;
    const real_t dtdz = dt / dz;

    CellIndex iCell_group = Ugroup.convert_index(iCell_U);
    HydroState3d qcons = Ugroup.at(iCell_group);

    CellIndex ixm = FluxX.convert_index(iCell_tmp);
    CellIndex ixp = ixm + offset_t{1,0,0};
    CellIndex iym = FluxY.convert_index(iCell_tmp);
    CellIndex iyp = iym + offset_t{0,1,0};
    CellIndex izm = FluxZ.convert_index(iCell_tmp);
    CellIndex izp = izm + offset_t{0,0,1};

    for(VarIndex var : {ID, IP, IU, IV, IW})
    {
      qcons[var] += FluxX(ixm, var) * dtdx ;
      qcons[var] -= FluxX(ixp, var) * dtdx ;
      qcons[var] += FluxY(iym, var) * dtdy ;
      qcons[var] -= FluxY(iyp, var) * dtdy ;
      qcons[var] += FluxZ(izm, var) * dtdz ;
      qcons[var] -= FluxZ(izp, var) * dtdz ;

      U2( iCell_U, var ) = qcons[var];
    }
  }

  KOKKOS_INLINE_FUNCTION
  HydroState3d compute_slope( const HydroState3d& qMinus_, 
                              const HydroState3d& q_, 
                              const HydroState3d& qPlus_ ) const
  {
    const int slope_type = params.settings.slope_type;

    assert(params.settings.slope_type == 1 || params.settings.slope_type == 2);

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
                                real_t dtdx, real_t dtdy, real_t dtdz ) const
  {
    const double gamma = params.settings.gamma0;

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

  KOKKOS_INLINE_FUNCTION
  HydroState3d reconstruct_state( const HydroState3d& source, 
                                  const HydroState3d& slope,
                                  real_t sign ) const
  {
    const double smallr = params.settings.smallr;

    HydroState3d res;

    res[ID] = source[ID] + sign * slope[ID] * 0.5;
    res[IP] = source[IP] + sign * slope[IP] * 0.5;
    res[IU] = source[IU] + sign * slope[IU] * 0.5;
    res[IV] = source[IV] + sign * slope[IV] * 0.5;
    res[IW] = source[IW] + sign * slope[IW] * 0.5;

    res[ID] = fmax(smallr, res[ID]);

    return res;
  }

  KOKKOS_INLINE_FUNCTION
  HydroState3d compute_flux( const HydroState3d& sourceL, const HydroState3d& sourceR, 
                            const HydroState3d& slopeL, const HydroState3d& slopeR,
                            ComponentIndex3D dir ) const
  {
    HydroState3d qL = reconstruct_state( sourceL, slopeL, 1 );
    HydroState3d qR = reconstruct_state( sourceR, slopeR, -1 );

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

};

} // namespace muscl_block
} // namespace dyablo 