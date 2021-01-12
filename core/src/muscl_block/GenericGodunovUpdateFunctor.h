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
public : 

  /**
   * Perform time integration (MUSCL Godunov 3D)
   * 
   * * The algorithm contains two stages (parallel loops)
   *  - one for slopes computations
   *  - one for flux / update computations
   *
   * input data is Ugroup / Qgroup (containing ghosted block data)
   * result is written in U2 (non ghosted block data)
   *
   * We start by computing slopes (along X,Y,Z directions) and
   * store results in locally allocated array (sized upon Qgroup).
   *
   * Then we compute fluxes (using Riemann solver) and perform
   * update directly in external array U2.
   * Loop through all cell (sub-)faces.
   **/ 
  static void godunov_unsplit_3d( const ForEachCell& foreach_cell,
                                  const HydroParams& params,
                                  const CellArray& Ugroup,
                                  const CellArray& U2,
                                  const CellArray& Qgroup,
                                  const InterfaceFlags& interface_flags,
                                  real_t dt)
  {
    GenericGodunovUpdateFunctor generic_godunov(params, Ugroup, U2, Qgroup, interface_flags, dt);

    int ghost_compute_slope = 1; //Need to compute slopes for 1st ghosts
    foreach_cell.foreach_cell("GenericGodunov:update_slopes_3d",
                              KOKKOS_LAMBDA( CellIndex iCell_group, CellIndex iCell_output,
                                             real_t dx, real_t dy, real_t dz )
    {
      generic_godunov.compute_slopes_3d(iCell_group);
    }, ghost_compute_slope);

    foreach_cell.foreach_cell("GenericGodunov:compute_sources",
                              KOKKOS_LAMBDA( CellIndex iCell_group, CellIndex iCell_output,
                                             real_t dx, real_t dy, real_t dz )
    {
      generic_godunov.compute_sources( iCell_group, iCell_output, dx, dy, dz);
    }, ghost_compute_slope);

    foreach_cell.foreach_subcell("GenericGodunov:compute_fluxes_and_update_3d",
                              KOKKOS_LAMBDA( int subcell, CellIndex iCell_group, CellIndex iCell_output,
                                             real_t dx, real_t dy, real_t dz )
    {
      generic_godunov.compute_fluxes(subcell, iCell_group, iCell_output, dx, dy, dz);
    }, 3, ghost_compute_slope);

    foreach_cell.foreach_cell("GenericGodunov:compute_fluxes_and_update_3d",
                              KOKKOS_LAMBDA( CellIndex iCell_group, CellIndex iCell_output,
                                             real_t dx, real_t dy, real_t dz )
    {
      generic_godunov.update(iCell_group, iCell_output, dx, dy, dz);
    });
  }

private:
  HydroParams params;
  CellArray Ugroup;
  CellArray Qgroup;
  CellArray U2;
  InterfaceFlags interface_flags;
  CellArray SlopesX, SlopesY, SlopesZ;
  CellArray FluxX, FluxY, FluxZ;
  CellArray Source;
  real_t dt;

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
  {
    SlopesX = CellArray::create_same_size("SlopesX", Qgroup);
    SlopesY = CellArray::create_same_size("SlopesY", Qgroup);
    if (params.dimType == THREE_D)
      SlopesZ = CellArray::create_same_size("SlopesZ", Qgroup);

    FluxX = CellArray::create_same_size("FluxX", Qgroup);
    FluxY = CellArray::create_same_size("FluxY", Qgroup);
    FluxZ = CellArray::create_same_size("FluxZ", Qgroup);
    Source = CellArray::create_same_size("Source", Qgroup);
  }

  /**
   * Compute primitive variables slopes in 
   * every direction for every component of a cell
   * 
   * Only slope_type 1 and 2 are supported.
   * 
   * Reads Qgroup and writes SlopesX/Y/Z
   *
   * \param[in] ib index to current cell
   */
  // ib is cell index in group
  KOKKOS_INLINE_FUNCTION
  void compute_slopes_3d(CellIndex ib) const
  {
    using offset_t = typename CellIndex::offset_t;

    // neighbor along x axis
    CellIndex ibp1 = ib + offset_t{ 1, 0, 0};
    CellIndex ibm1 = ib + offset_t{-1, 0, 0};

    SlopesX(ib, ID) =
        slope_unsplit_scalar(ib, ibp1, ibm1, ID);
    SlopesX(ib, IP) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IP);
    SlopesX(ib, IU) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IU);
    SlopesX(ib, IV) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IV);
    SlopesX(ib, IW) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IW);

    // neighbor along y axis
    ibp1 = ib + offset_t{0, 1, 0};
    ibm1 = ib + offset_t{0,-1, 0};

    SlopesY(ib, ID) =
        slope_unsplit_scalar(ib, ibp1, ibm1, ID);
    SlopesY(ib, IP) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IP);
    SlopesY(ib, IU) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IU);
    SlopesY(ib, IV) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IV);
    SlopesY(ib, IW) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IW);

    // neighbor along z axis
    ibp1 = ib + offset_t{0,0, 1};
    ibm1 = ib + offset_t{0,0,-1};

    SlopesZ(ib, ID) =
        slope_unsplit_scalar(ib, ibp1, ibm1, ID);
    SlopesZ(ib, IP) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IP);
    SlopesZ(ib, IU) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IU);
    SlopesZ(ib, IV) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IV);
    SlopesZ(ib, IW) =
        slope_unsplit_scalar(ib, ibp1, ibm1, IW);
  }

  /**
   * Compute fluxes (using Riemann solver) and perform
   * update directly in external array U2.
   * 
   * @param iCell cell index in group data
   * @param iCell_non_ghosted cell index in global user data
   * @param dx,dy,dz cell dimensions
   * 
   * @note this version is non-conservative because non-conforming interfaces are not taken into account
   **/
  KOKKOS_INLINE_FUNCTION
  void compute_fluxes(int subcell, CellIndex iCell, CellIndex iCell_non_ghosted, 
                      real_t dx, real_t dy, real_t dz) const
  {
    using offset_t = typename CellIndex::offset_t;

    const real_t dtdx = dt / dx;
    const real_t dtdy = dt / dy;
    const real_t dtdz = dt / dz;

    // get current location primitive variables state
    HydroState3d qprim = get_prim_variables<HydroState3d>(iCell);
    // GravityField gc = get_gravity_field(iCell);
    // GravityField g;

    //auto process_axis = [&]( ComponentIndex3D dir)
    ComponentIndex3D dir = (ComponentIndex3D)subcell;
    {
      offset_t offsets = {0,0,0};
      offsets[dir] = -1; 

      //int32_t ioffset = - ( offsets[IX] + bx_g * offsets[IY] + bx_g*by_g*offsets[IZ] );
      
      CellIndex iCell_neighbor = iCell + offsets;

      // get state in neighbor along dir
      HydroState3d qprim_n = get_prim_variables<HydroState3d>(iCell_neighbor);

      // reconstruct "left/right" state (offset is negated compared to other cell)
      offset_t reconstruct_offset_out = {(int8_t)(-offsets[IX]), 
                                         (int8_t)(-offsets[IY]), 
                                         (int8_t)(-offsets[IZ])};
      HydroState3d qout =
          reconstruct_state_3d(qprim_n, iCell_neighbor, reconstruct_offset_out, dtdx, dtdy, dtdz);

      // step 2 : reconstruct state in current cell 
      HydroState3d qin = reconstruct_state_3d(qprim, iCell, offsets, dtdx, dtdy, dtdz);

      // step 3 : compute gravity
      // if (has_gravity) {
      //   assert(false); // 3d gravity not implemented
      //   apply_gravity_prediction(qin, gc); // Prediction for local cell
      //   g = get_gravity_field(ig + ioffset, iOct_local);
      //   apply_gravity_prediction(qout, g); // Prediction for neighbor cell
      // }

      HydroState3d& qL = qout;
      HydroState3d& qR = qin;

      VarIndex swap_component = (dir==IX) ? IU : (dir==IY) ? IV : IW;

      // riemann solver along Y or Z direction requires to 
      // swap velocity components
      swap(qL[IU], qL[swap_component]);
      swap(qR[IU], qR[swap_component]);

      // step 4 : compute flux (Riemann solver)
      HydroState3d flux = riemann_hydro(qL, qR, params);

      swap(flux[IU], flux[swap_component]);

      // step 5 : accumulate flux in current cell
      if( dir == IX )
      {
        FluxX(iCell, ID) = flux[ID];
        FluxX(iCell, IP) = flux[IP];
        FluxX(iCell, IU) = flux[IU];
        FluxX(iCell, IV) = flux[IV];
        FluxX(iCell, IW) = flux[IW];
      }
      else if( dir == IY )
      {
        FluxY(iCell, ID) = flux[ID];
        FluxY(iCell, IP) = flux[IP];
        FluxY(iCell, IU) = flux[IU];
        FluxY(iCell, IV) = flux[IV];
        FluxY(iCell, IW) = flux[IW];
      }
      else //if( dir == IZ )
      {
        FluxZ(iCell, ID) = flux[ID];
        FluxZ(iCell, IP) = flux[IP];
        FluxZ(iCell, IU) = flux[IU];
        FluxZ(iCell, IV) = flux[IV];
        FluxZ(iCell, IW) = flux[IW];
      }
    }
  }

  KOKKOS_INLINE_FUNCTION
  void compute_sources(CellIndex iCell, CellIndex iCell_non_ghosted, 
                      real_t dx, real_t dy, real_t dz) const
  {
    using offset_t = typename CellIndex::offset_t;

    const real_t dtdx = dt / dx;
    const real_t dtdy = dt / dy;
    const real_t dtdz = dt / dz;

    // get current location primitive variables state
    HydroState3d qprim = get_prim_variables<HydroState3d>(iCell);
    write_source_3d(qprim, iCell, dtdx, dtdy, dtdz);
  }

  KOKKOS_INLINE_FUNCTION
  void update(CellIndex iCell, CellIndex iCell_non_ghosted, 
                       real_t dx, real_t dy, real_t dz) const
  {
    using offset_t = typename CellIndex::offset_t;

    const real_t dtdx = dt / dx;
    const real_t dtdy = dt / dy;
    const real_t dtdz = dt / dz;

    HydroState3d qcons = get_cons_variables<HydroState3d>(iCell);

    for(VarIndex var : {ID, IP, IU, IV, IW})
    {
      qcons[var] += FluxX(iCell        , var) * dtdx ;
      qcons[var] -= FluxX(iCell+offset_t{1,0,0}, var) * dtdx ;
      qcons[var] += FluxY(iCell        , var) * dtdy ;
      qcons[var] -= FluxY(iCell+offset_t{0,1,0}, var) * dtdy ;
      qcons[var] += FluxZ(iCell        , var) * dtdz ;
      qcons[var] -= FluxZ(iCell+offset_t{0,0,1}, var) * dtdz ;

      U2( iCell_non_ghosted, var ) = qcons[var];
    }
  }


  /**
   * Get conservative variables state vector.
   *
   * \param[in] index identifies location in the ghosted block
   * \param[in] iOct_local identifies octant (local index relative to
   *            a group of octant)
   */
  template <class HydroState>
  KOKKOS_INLINE_FUNCTION
  HydroState
  get_cons_variables(const CellIndex& iCell) const
  {
    HydroState q;

    q[ID] = Ugroup( iCell, ID );
    q[IP] = Ugroup( iCell, IP );
    q[IU] = Ugroup( iCell, IU );
    q[IV] = Ugroup( iCell, IV );
    if (std::is_same<HydroState, HydroState3d>::value)
      q[IW] = Ugroup( iCell, IW );

    return q;

  } // get_cons_variables

  /**
   * Get primitive variables state vector.
   *
   * \param[in] index identifies location in the ghosted block
   * \param[in] iOct_local identifies octant (local index relative to
   *            a group of octant)
   */
  template <class HydroState>
  KOKKOS_INLINE_FUNCTION
      HydroState
      get_prim_variables(const CellIndex& iCell) const
  {

    HydroState q;

    q[ID] = Qgroup( iCell, ID );
    q[IP] = Qgroup( iCell, IP );
    q[IU] = Qgroup( iCell, IU );
    q[IV] = Qgroup( iCell, IV );
    if (std::is_same<HydroState, HydroState3d>::value)
      q[IW] = Qgroup( iCell, IW );

    return q;

  } // get_prim_variables

  /**
   * Compute primitive variables slopes (dq) for one component from q and its neighbors.
   * 
   * Only slope_type 1 and 2 are supported.
   *
   * Please note that indexes ic, ip and im refer to cell index
   * computed in the full ghosted block.
   *
   * \param[in] ic index to current cell
   * \param[in] ip index to next cell
   * \param[in] im index to previous block
   * \param[in] ivar identifies which variables to read
   *
   * \return dq limited slope (scalar)
   */
  KOKKOS_INLINE_FUNCTION
  real_t slope_unsplit_scalar(CellIndex ic,
                              CellIndex ip,
                              CellIndex im,
                              VarIndex ivar) const
  {
    const real_t slope_type = params.settings.slope_type;

    real_t dq = 0;

    if (slope_type == 1 or slope_type == 2)
    {
      const real_t q = Qgroup(ic, ivar);
      const real_t qPlus = Qgroup(ip, ivar);
      const real_t qMinus = Qgroup(im, ivar);

      // slopes in first coordinate direction
      const real_t dlft = slope_type * (q - qMinus);
      const real_t drgt = slope_type * (qPlus - q);
      const real_t dcen = HALF_F * (qPlus - qMinus);
      const real_t dsgn = (dcen >= ZERO_F) ? ONE_F : -ONE_F;
      if( std::isnan(dlft) or std::isnan(drgt)  ) return std::nan("");
      const real_t slop = fmin(FABS(dlft), FABS(drgt));
      real_t dlim = slop;
      if ((dlft * drgt) <= ZERO_F)
        dlim = ZERO_F;
      dq = dsgn * fmin(dlim, FABS(dcen));
    }

    return dq;

  } // slope_unsplit_scalar

  /**
   * Reconstruct an hydro state at a cell border location specified by offsets (3d version).
   *
   * \sa reconstruct_state_2d
   */
  KOKKOS_INLINE_FUNCTION
  HydroState3d reconstruct_state_3d(const HydroState3d& q,
                                    const CellIndex& iCell,
                                    typename CellIndex::offset_t offsets,
                                    real_t dtdx,
                                    real_t dtdy,
                                    real_t dtdz) const
  {
    const double gamma = params.settings.gamma0;
    const double smallr = params.settings.smallr;

    // retrieve primitive variables in current quadrant
    const real_t r = q[ID];
    const real_t p = q[IP];
    const real_t u = q[IU];
    const real_t v = q[IV];
    const real_t w = q[IW];

    // retrieve variations = dx * slopes
    const real_t drx = SlopesX(iCell, ID) * 0.5;
    const real_t dpx = SlopesX(iCell, IP) * 0.5;
    const real_t dux = SlopesX(iCell, IU) * 0.5;
    const real_t dvx = SlopesX(iCell, IV) * 0.5;
    const real_t dwx = SlopesX(iCell, IW) * 0.5;    
    const real_t dry = SlopesY(iCell, ID) * 0.5;
    const real_t dpy = SlopesY(iCell, IP) * 0.5;
    const real_t duy = SlopesY(iCell, IU) * 0.5;
    const real_t dvy = SlopesY(iCell, IV) * 0.5;
    const real_t dwy = SlopesY(iCell, IW) * 0.5;    
    const real_t drz = SlopesZ(iCell, ID) * 0.5;
    const real_t dpz = SlopesZ(iCell, IP) * 0.5;
    const real_t duz = SlopesZ(iCell, IU) * 0.5;
    const real_t dvz = SlopesZ(iCell, IV) * 0.5;
    const real_t dwz = SlopesZ(iCell, IW) * 0.5;

    // source terms (with transverse derivatives)
    const real_t sr0 = Source(iCell, ID);
    const real_t sp0 = Source(iCell, IP);
    const real_t su0 = Source(iCell, IU);
    const real_t sv0 = Source(iCell, IV);
    const real_t sw0 = Source(iCell, IW); 

    // reconstruct state on interface
    HydroState3d qr;

    qr[ID] = r + sr0 + offsets[IX] * drx + offsets[IY] * dry + offsets[IZ] * drz;
    qr[IP] = p + sp0 + offsets[IX] * dpx + offsets[IY] * dpy + offsets[IZ] * dpz;
    qr[IU] = u + su0 + offsets[IX] * dux + offsets[IY] * duy + offsets[IZ] * duz;
    qr[IV] = v + sv0 + offsets[IX] * dvx + offsets[IY] * dvy + offsets[IZ] * dvz;
    qr[IW] = w + sw0 + offsets[IX] * dwx + offsets[IY] * dwy + offsets[IZ] * dwz;

    qr[ID] = fmax(smallr, qr[ID]);

    return qr;

  } // reconstruct_state_3d

  KOKKOS_INLINE_FUNCTION
  void write_source_3d(const HydroState3d& q,
                                    const CellIndex& iCell,
                                    real_t dtdx,
                                    real_t dtdy,
                                    real_t dtdz) const
  {
    const double gamma = params.settings.gamma0;
    const double smallr = params.settings.smallr;

    // retrieve primitive variables in current quadrant
    const real_t r = q[ID];
    const real_t p = q[IP];
    const real_t u = q[IU];
    const real_t v = q[IV];
    const real_t w = q[IW];

    // retrieve variations = dx * slopes
    const real_t drx = SlopesX(iCell, ID) * 0.5;
    const real_t dpx = SlopesX(iCell, IP) * 0.5;
    const real_t dux = SlopesX(iCell, IU) * 0.5;
    const real_t dvx = SlopesX(iCell, IV) * 0.5;
    const real_t dwx = SlopesX(iCell, IW) * 0.5;    
    const real_t dry = SlopesY(iCell, ID) * 0.5;
    const real_t dpy = SlopesY(iCell, IP) * 0.5;
    const real_t duy = SlopesY(iCell, IU) * 0.5;
    const real_t dvy = SlopesY(iCell, IV) * 0.5;
    const real_t dwy = SlopesY(iCell, IW) * 0.5;    
    const real_t drz = SlopesZ(iCell, ID) * 0.5;
    const real_t dpz = SlopesZ(iCell, IP) * 0.5;
    const real_t duz = SlopesZ(iCell, IU) * 0.5;
    const real_t dvz = SlopesZ(iCell, IV) * 0.5;
    const real_t dwz = SlopesZ(iCell, IW) * 0.5;

    // source terms (with transverse derivatives)
    const real_t sr0 = (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy + (-w * drz - dwz * r) * dtdz;
    const real_t su0 = (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy + (-w * duz) * dtdz;
    const real_t sv0 = (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy + (-w * dvz) * dtdz;
    const real_t sw0 = (-u * dwx) * dtdx + (-v * dwy) * dtdy + (-w * dwz - dpz / r) * dtdz;
    const real_t sp0 = (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy + (-w * dpz - dwz * gamma * p) * dtdz;

    Source(iCell, ID) = sr0;
    Source(iCell, IP) = sp0;
    Source(iCell, IU) = su0;
    Source(iCell, IV) = sv0;
    Source(iCell, IW) = sw0;
  }
};

} // namespace muscl_block
} // namespace dyablo 