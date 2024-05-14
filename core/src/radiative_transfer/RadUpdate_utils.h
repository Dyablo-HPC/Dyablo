#pragma once

#include "hydro/HydroUpdate_utils.h"

namespace dyablo {


/**
 * @brief Computes the slope for a given state according to given neighbors
 * 
 * @tparam ndim the number of dimensions
 * @param qMinus_ the "left" neighbor considered
 * @param q_ the current cell state
 * @param qPlus_ the "right" neighbor considered
 * @param dL the relative distance separating q_ from qMinus_
 * @param dR the relative distance separating q_ from qPlus_
 * @return the slope for each variable of q_
 * 
 * @note the relative distance is expressed in units of the size of the current cell.
 *       hence, if the neighbor has the same size, the distance will be 1.0. If the neighbor
 *       is bigger, it will be 3/2 and if it is smaller it will be 3/4.
 */
template< int ndim, typename PrimState >
KOKKOS_INLINE_FUNCTION
PrimState compute_slopeRad( const PrimState& qMinus, 
                         const PrimState& q, 
                         const PrimState& qPlus, 
                         real_t dL, real_t dR)
{
  auto dqp = (qPlus - q)  / dR;
  auto dqm = (q - qMinus) / dL;
  
  PrimState dq{};
  state_foreach_var( [](real_t& res, real_t dvp, real_t dvm) {
    if (dvp * dvm <= 0.0)
      res = 0.0;
    else
      res = fabs(dvp) > fabs(dvm) ? dvm : dvp;
  }, dq, dqp, dqm);

  return dq*0;
}


/**
 * @brief Calculates one Euler hydro time-step given an input. where Uout = U+dt*dU/dt
 *        and dU/dt is calculated using a Godunov method.
 * 
 * @tparam ndim the number of dimensions 
 * @tparam CellIndex the type of index on the array U
 * @tparam PatchArray the type of patch array for the run
 * @tparam ArrayIn the type of array provided as input
 * @tparam ArrayOut the type of array provided as output
 * 
 * @param params the hydro parameters of the run
 * @param dir the direction for the update
 * @param iCell_Uout the index of the cell where the results will be written
 * @param U the input array
 * @param Qgroup a ghosted array holding primitive variables
 * @param dt the timestep
 * @param ddir the size of the current cell
 * @param Uout the output array 
 */
template<int ndim, 
         typename State,
         typename CellIndex, 
         typename PatchArray, 
         typename ArrayIn,
         typename ArrayOut>
KOKKOS_INLINE_FUNCTION
void euler_updateRad(const RiemannParams&     params, 
                        ComponentIndex3D   dir, 
                  const CellIndex&         iCell_Uout,
                  const ArrayIn&           U,
                  const PatchArray&        Qgroup,
                  const real_t             dt,
                  const real_t             ddir,
                  const BoundaryConditions bc_manager,
                  const ArrayOut&          Uout)
{
  using PrimState = typename State::PrimState;
  using ConsState = typename State::ConsState;

  typename CellIndex::offset_t offsetm = {};
  typename CellIndex::offset_t offsetp = {};
  offsetm[dir] = -1;
  offsetp[dir] = 1;

  CellIndex ib = Qgroup.convert_index(iCell_Uout);
  ConsState fluxL{}; 
  ConsState fluxR{};
  PrimState qC{}, qL{}, qR{};
  getPrimitiveState<ndim>(Qgroup, ib, qC);
  getPrimitiveState<ndim>(Qgroup, ib + offsetm, qL);
  getPrimitiveState<ndim>(Qgroup, ib + offsetp, qR);
  PrimState qLL{}, qRR{};
  const real_t dtddir = dt / ddir;

  // Getting the current cell in U
  // U and Uout don't necessarily have the same size so we have to do this
  CellIndex iin = U.getShape().convert_index(iCell_Uout);

  // Left and right cells and level diffs
  CellIndex iUinL = iin.getNeighbor_ghost(offsetm, U.getShape());
  CellIndex iUinR = iin.getNeighbor_ghost(offsetp, U.getShape());
  int ldiff_L = iUinL.level_diff();
  int ldiff_R = iUinR.level_diff();

  /**
   *  Slope and fluxes distances with AMR see dyablo doc sec.3.3
   *
   * . ds_factors is the distance between the cell centers along the direction, 
   *              in units of the current cell size. The table has three couples
   *              of values. Each couple corresponds to a level_diff() value
   *              and in the couple (A, B), A corresponds to the distance between
   *              the two furthest points, and B between the center of the current
   *              cell and the next.
   * . df_factors is the distance between the cell center and the interface along
   *              As for ds_factors it is scaled in the units of the current cell size.
   *              The first value of the couple represents the distance between the 
   *              cell center of the next cell across the boundary and the interface.
   *              The second value is the distance between the current cell center
   *              and the interface  
   * 
   * Use cases : 
   * 1- Same size neighbors (ds/df_factors[1]) :
   *                
   *       |<----->| ds[1][1]
   *               |<----->| ds[1][0]
   *   +-------+-------+-------+
   *   |       |       |       |
   *   |   x   |   x   |   x   |
   *   |       |       |       |
   *   +-------+-------+-------+
   *       |<->| df[1][1]
   *           |<->| df[1][0]
   * 
   * 2- Smaller neighbors (ds/df_factors[0])
   * 
   *       |<--->| ds[0][1]
   *             |<->| ds[0][0]
   *   +-------+---+---+
   *   |       | x | x |
   *   |   x   +---+---+
   *   |       | x | x |
   *   +-------+---+---+
   *       |<->| df[0][1]
   *           |-| df[0][0]
   * 
   * 3- Larger neighbors (ds/df_factors[2])
   *   
   * 
   *       |<--------->| ds[2][1]
   *                   |<------------->| ds[2][0]
   *   +-------+---------------+---------------+
   *   |       |               |               |
   *   |   x   |               |               |
   *   |       |               |               |
   *   +-------+       x       |       x       |
   *   |       |               |               |
   *   |   x   |               |               |
   *   |       |               |               |
   *   +-------+---------------+---------------+
   *       |<->| df[2][1]
   *           |<----->| df[2][0]
   **/
  const real_t ds_factors[3][2] {{0.5, 0.75}, {1.0, 1.0}, {2.0, 1.5}};
  const real_t df_factors[3][2] {{0.25, 0.5}, {0.5, 0.5}, {1.0, 0.5}};
  real_t dslope_LL = ds_factors[ldiff_L+1][0];
  real_t dslope_L  = ds_factors[ldiff_L+1][1];
  real_t dslope_RR = ds_factors[ldiff_R+1][0];
  real_t dslope_R  = ds_factors[ldiff_R+1][1];
  real_t dflux_LL  = df_factors[ldiff_L+1][0];
  real_t dflux_LR  = df_factors[ldiff_L+1][1];
  real_t dflux_RL  = df_factors[ldiff_R+1][1]; // this is not an error
  real_t dflux_RR  = df_factors[ldiff_R+1][0];

  // Output pressures, necessary for the well-balanced solver
  real_t poutL, poutR;

  // XXXX fake gravity info. Otherwise copy method compute_euler_flux here
  GravityInfo ginfo {0, 0, 0, false, false};
  
  // == Left interface
  // 1- Same size or bigger
  if (ldiff_L >= 0) {
    if (ldiff_L > 0) {
      ConsState uLL{};
      getConservativeState<ndim>(U, iUinL + offsetm, uLL);
      qLL = consToPrim<ndim>(uLL, params.gamma0);
    }
    else 
      getPrimitiveState<ndim>(Qgroup, ib + offsetm + offsetm, qLL);

    const PrimState slopeL = compute_slopeRad<ndim>(qLL, qL, qC, dslope_LL, dslope_L);
    
    // Central slope when looking left and right.
    // The idea here is that if you are looking right and that your left neighbor is smaller, the default 
    // SlopeC can induce a loss of conservation. For slope recreation in those cases you just use the averaged
    // value of qR (so with a cell size equal to the current one).
    // SlopeCL considers a right averaged value, SlopeCR considers a left averaged value
    const PrimState slopeCL = compute_slopeRad<ndim>(qL, qC, qR, dslope_L, 1.0);
    fluxL = compute_euler_flux<ndim, State>(qL, qC, slopeL, slopeCL, dir, params, dflux_LL, dflux_LR, dt, ddir, ginfo, poutL);
  }
  // 2- Smaller
  else {
    constexpr real_t fac = (ndim == 2 ? 0.5 : 0.25);
    foreach_smaller_neighbor<ndim>(iUinL, offsetm, U.getShape(), 
                [&](const CellIndex& iCell_neighbor)
              {
                ConsState uL{}, uLL{};
                getConservativeState<ndim>(U, iCell_neighbor, uL);
                getConservativeState<ndim>(U, iCell_neighbor + offsetm, uLL);

                const PrimState qL = consToPrim<ndim>(uL, params.gamma0);
                qLL = consToPrim<ndim>(uLL, params.gamma0);
                const PrimState slopeC = compute_slopeRad<ndim>(qL, qC, qR, dslope_L, dslope_R);
                const PrimState slopeL = compute_slopeRad<ndim>(qLL, qL, qC, dslope_LL, dslope_L);
                real_t pout_tmp;
                fluxL += compute_euler_flux<ndim, State>(qL, qC, slopeL, slopeC, dir, params, dflux_LL, dflux_LR, dt, ddir, ginfo, pout_tmp);
                poutL += pout_tmp;
              });
    fluxL *= fac; 
    poutL *= fac;
  }

  // == Right interface
  // 1- Same size or bigger
  if (ldiff_R >= 0) {
    if (ldiff_R > 0) {
      ConsState uRR{};
      getConservativeState<ndim>(U, iUinR + offsetp, uRR);
      qRR = consToPrim<ndim>(uRR, params.gamma0); 
    }
    else
      getPrimitiveState<ndim>(Qgroup, ib + offsetp + offsetp, qRR);

    const PrimState slopeR = compute_slopeRad<ndim>(qC, qR, qRR, dslope_R, dslope_RR);
    
    PrimState slopeCR = compute_slopeRad<ndim>(qL, qC, qR, 1.0, dslope_R);
    fluxR = compute_euler_flux<ndim, State>(qC, qR, slopeCR, slopeR, dir, params, dflux_RL, dflux_RR, dt, ddir, ginfo, poutR);
  }
  // 2- Smaller :
  else {
    constexpr real_t fac = (ndim == 2 ? 0.5 : 0.25);

    foreach_smaller_neighbor<ndim>(iUinR, offsetp, U.getShape(), 
                [&](const CellIndex& iCell_neighbor)
              {
                ConsState uR{}, uRR{};
                getConservativeState<ndim>(U, iCell_neighbor, uR);
                getConservativeState<ndim>(U, iCell_neighbor + offsetp, uRR);

                const PrimState qR = consToPrim<ndim>(uR, params.gamma0);
                qRR = consToPrim<ndim>(uRR, params.gamma0);
                const PrimState slopeC = compute_slopeRad<ndim>(qL, qC, qR,  dslope_L, dslope_R);
                const PrimState slopeR = compute_slopeRad<ndim>(qC, qR, qRR, dslope_R, dslope_RR);
                real_t pout_tmp;
                fluxR += compute_euler_flux<ndim, State>(qC, qR, slopeC, slopeR, dir, params, dflux_RL, dflux_RR, dt, ddir, ginfo, pout_tmp);
                poutR += pout_tmp;
              });
    fluxR *= fac;      
    poutR *= fac;
  }

  // Specific treatments at boundary
  //
  // In the case of Well-balancing the solver we make sure HSE is respected at the boundaries
  // by enforcing an equilibrium between the two sides of the cell.
  // This allows the gravity term to be computed using fluxes with no escape of matter
  // or energy from the domain
  if (iUinL.is_boundary()) {
    if (bc_manager.bc_min[dir] == BC_USER)
      fluxL = bc_manager.template overrideBoundaryFlux<ndim, State>(fluxL, qC, dir, true);
  }
  if (iUinR.is_boundary()) {
    if (bc_manager.bc_max[dir] == BC_USER)
      fluxR = bc_manager.template overrideBoundaryFlux<ndim, State>(fluxR, qC, dir, false);
  }

  ConsState u{};
  getConservativeState<ndim>(Uout, iCell_Uout, u);
  u += (fluxL - fluxR) * dtddir;

  // tester fluxL
 // if(fluxR.fx_rad>0)
  //printf("rad update : %f\n", fluxR.fx_rad);

  setConservativeState<ndim>(Uout, iCell_Uout, u);
}

}
