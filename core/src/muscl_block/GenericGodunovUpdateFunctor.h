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
   * 
   * Only slope_type 1 and 2 are supported.
   * 
   * Reads Qgroup and writes SlopesX/Y/Z
   *
   * \param[in] ib index to current cell
   */
  // ib is cell index in group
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

    {
      // neighbor along x axis
      CellIndex ibp1 = ib + offset_t{ 1, 0, 0};
      CellIndex ibm1 = ib + offset_t{-1, 0, 0};

      sx[ID] = slope_unsplit_scalar(ib, ibp1, ibm1, ID);
      sx[IP] = slope_unsplit_scalar(ib, ibp1, ibm1, IP);
      sx[IU] = slope_unsplit_scalar(ib, ibp1, ibm1, IU);
      sx[IV] = slope_unsplit_scalar(ib, ibp1, ibm1, IV);
      sx[IW] = slope_unsplit_scalar(ib, ibp1, ibm1, IW);
      CellIndex iCell_x = SlopesX.convert_index(itmp);
      if(iCell_x.is_valid())
      {
        SlopesX(iCell_x, ID) = sx[ID];
        SlopesX(iCell_x, IP) = sx[IP];
        SlopesX(iCell_x, IU) = sx[IU];
        SlopesX(iCell_x, IV) = sx[IV];
        SlopesX(iCell_x, IW) = sx[IW];
      }
    }

    {
      // neighbor along y axis
      CellIndex ibp1 = ib + offset_t{0, 1, 0};
      CellIndex ibm1 = ib + offset_t{0,-1, 0};

      sy[ID] = slope_unsplit_scalar(ib, ibp1, ibm1, ID);
      sy[IP] = slope_unsplit_scalar(ib, ibp1, ibm1, IP);
      sy[IU] = slope_unsplit_scalar(ib, ibp1, ibm1, IU);
      sy[IV] = slope_unsplit_scalar(ib, ibp1, ibm1, IV);
      sy[IW] = slope_unsplit_scalar(ib, ibp1, ibm1, IW);
      CellIndex iCell_y = SlopesY.convert_index(itmp);
      if(iCell_y.is_valid())
      {
        SlopesY(iCell_y, ID) = sy[ID];
        SlopesY(iCell_y, IP) = sy[IP];
        SlopesY(iCell_y, IU) = sy[IU];
        SlopesY(iCell_y, IV) = sy[IV];
        SlopesY(iCell_y, IW) = sy[IW];
      }
    }

    {      
      // neighbor along z axis
      CellIndex ibp1 = ib + offset_t{0,0, 1};
      CellIndex ibm1 = ib + offset_t{0,0,-1};

      sz[ID] = slope_unsplit_scalar(ib, ibp1, ibm1, ID);
      sz[IP] = slope_unsplit_scalar(ib, ibp1, ibm1, IP);
      sz[IU] = slope_unsplit_scalar(ib, ibp1, ibm1, IU);
      sz[IV] = slope_unsplit_scalar(ib, ibp1, ibm1, IV);
      sz[IW] = slope_unsplit_scalar(ib, ibp1, ibm1, IW);
      CellIndex iCell_z = SlopesZ.convert_index(itmp);
      if(iCell_z.is_valid())
      {
        SlopesZ(iCell_z, ID) = sz[ID];
        SlopesZ(iCell_z, IP) = sz[IP];
        SlopesZ(iCell_z, IU) = sz[IU];
        SlopesZ(iCell_z, IV) = sz[IV];
        SlopesZ(iCell_z, IW) = sz[IW];
      }
    }

    {
      const real_t dtdx = dt / dx;
      const real_t dtdy = dt / dy;
      const real_t dtdz = dt / dz;
      HydroState3d qprim = get_prim_variables<HydroState3d>(ib);
      write_source_3d(qprim, sx, sy, sz, itmp, dx, dy, dz, Source );
    }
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
  void compute_fluxes(int subcell, CellIndex iCell_tmp, 
                      const PatchArray& Slopes,
                      const PatchArray& Source,
                      PatchArray& Flux
                      ) const
  {
    CellIndex iCell_flux = Flux.convert_index(iCell_tmp);
    if(!iCell_flux.is_valid()) return;

    using offset_t = typename CellIndex::offset_t;

    //auto process_axis = [&]( ComponentIndex3D dir)
    ComponentIndex3D dir = (ComponentIndex3D)subcell;
    {
      int sign = -1;
      
      CellIndex iCell_neighbor = 
        iCell_tmp.getNeighbor( offset_t{sign*(dir == IX),
                                              sign*(dir == IY),
                                              sign*(dir == IZ) } );
      if(!iCell_neighbor.is_valid()) return;                                         

      // Reconstruct state in current and neighbor cells
      HydroState3d qL = reconstruct_state_3d(iCell_neighbor, -sign,
                                              Slopes, Source); 
      HydroState3d qR = reconstruct_state_3d(iCell_tmp, sign,
                                              Slopes, Source);

      VarIndex swap_component = (dir==IX) ? IU : (dir==IY) ? IV : IW;

      // riemann solver along Y or Z direction requires to 
      // swap velocity components
      swap(qL[IU], qL[swap_component]);
      swap(qR[IU], qR[swap_component]);

      // step 4 : compute flux (Riemann solver)
      HydroState3d flux = riemann_hydro(qL, qR, params);

      swap(flux[IU], flux[swap_component]);

      // step 5 : store flux
      Flux(iCell_flux, ID) = flux[ID];
      Flux(iCell_flux, IP) = flux[IP];
      Flux(iCell_flux, IU) = flux[IU];
      Flux(iCell_flux, IV) = flux[IV];
      Flux(iCell_flux, IW) = flux[IW];
    }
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

    CellIndex iCell_group = Qgroup.convert_index(iCell_U);
    HydroState3d qcons = get_cons_variables<HydroState3d>(iCell_group);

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
  HydroState3d reconstruct_state_3d(const CellIndex& iCell,
                                    real_t sign,
                                    const PatchArray& Slopes,
                                    const PatchArray& Source) const
  {
    const double smallr = params.settings.smallr;

    // retrieve variations = dx * slopes
    CellIndex iCell_Slopes = Slopes.convert_index(iCell);
    const real_t dr = Slopes(iCell_Slopes, ID) * 0.5;
    const real_t dp = Slopes(iCell_Slopes, IP) * 0.5;
    const real_t du = Slopes(iCell_Slopes, IU) * 0.5;
    const real_t dv = Slopes(iCell_Slopes, IV) * 0.5;
    const real_t dw = Slopes(iCell_Slopes, IW) * 0.5;    

    // source terms (with transverse derivatives)
    const real_t sr0 = Source(iCell, ID);
    const real_t sp0 = Source(iCell, IP);
    const real_t su0 = Source(iCell, IU);
    const real_t sv0 = Source(iCell, IV);
    const real_t sw0 = Source(iCell, IW); 

    // reconstruct state on interface
    HydroState3d qr;

    qr[ID] = sr0 + sign * dr;
    qr[IP] = sp0 + sign * dp;
    qr[IU] = su0 + sign * du;
    qr[IV] = sv0 + sign * dv;
    qr[IW] = sw0 + sign * dw;

    qr[ID] = fmax(smallr, qr[ID]);

    return qr;

  } // reconstruct_state_3d

  KOKKOS_INLINE_FUNCTION
  void write_source_3d( const HydroState3d& q,
                        const HydroState3d& sx,
                        const HydroState3d& sy,
                        const HydroState3d& sz,
                        const CellIndex& iCell,
                        real_t dtdx,
                        real_t dtdy,
                        real_t dtdz,
                        
                        PatchArray& Source) const
  {
    const double gamma = params.settings.gamma0;

    // retrieve primitive variables in current quadrant
    const real_t r = q[ID];
    const real_t p = q[IP];
    const real_t u = q[IU];
    const real_t v = q[IV];
    const real_t w = q[IW];

    // retrieve variations = dx * slopes
    const real_t drx = sx[ID] * 0.5;
    const real_t dpx = sx[IP] * 0.5;
    const real_t dux = sx[IU] * 0.5;
    const real_t dvx = sx[IV] * 0.5;
    const real_t dwx = sx[IW] * 0.5;    
    const real_t dry = sy[ID] * 0.5;
    const real_t dpy = sy[IP] * 0.5;
    const real_t duy = sy[IU] * 0.5;
    const real_t dvy = sy[IV] * 0.5;
    const real_t dwy = sy[IW] * 0.5;    
    const real_t drz = sz[ID] * 0.5;
    const real_t dpz = sz[IP] * 0.5;
    const real_t duz = sz[IU] * 0.5;
    const real_t dvz = sz[IV] * 0.5;
    const real_t dwz = sz[IW] * 0.5;

    // source terms (with transverse derivatives)
    const real_t sr0 = (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy + (-w * drz - dwz * r) * dtdz;
    const real_t su0 = (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy + (-w * duz) * dtdz;
    const real_t sv0 = (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy + (-w * dvz) * dtdz;
    const real_t sw0 = (-u * dwx) * dtdx + (-v * dwy) * dtdy + (-w * dwz - dpz / r) * dtdz;
    const real_t sp0 = (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy + (-w * dpz - dwz * gamma * p) * dtdz;

    Source(iCell, ID) = r + sr0;
    Source(iCell, IP) = p + sp0;
    Source(iCell, IU) = u + su0;
    Source(iCell, IV) = v + sv0;
    Source(iCell, IW) = w + sw0;
  }
};

} // namespace muscl_block
} // namespace dyablo 