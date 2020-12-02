/**
 * \file MusclBlockGodunovUpdateFunctor.h
 * \author Pierre Kestener
 */
#ifndef MUSCL_BLOCK_GODUNOV_UPDATE_HYDRO_FUNCTOR_H_
#define MUSCL_BLOCK_GODUNOV_UPDATE_HYDRO_FUNCTOR_H_

#include "shared/kokkos_shared.h"
#include "shared/FieldManager.h"
#include "shared/HydroState.h"

#include "shared/LightOctree.h"
#include "shared/RiemannSolvers.h"
#include "shared/bc_utils.h"

// utils hydro
#include "shared/utils_hydro.h"

// utils block
#include "muscl_block/utils_block.h"


namespace dyablo
{

namespace muscl_block
{

/*************************************************/
/*************************************************/
/*************************************************/
/**
 * Perform time integration (MUSCL Godunov) update functor.
 *
 * This functor contains actually two stages (parallel loops)
 *  - one for slopes computations
 *  - one for flux / update computations
 *
 * input data is Ugroup (containing ghosted block data)
 *
 * We start by computing slopes (along X,Y,Z directions) and
 * store results in locally allocated array (sized upon Qgroup).
 *
 * Then we compute fluxes (using Riemann solver) and perform
 * update directly in external array U2.
 * Loop through all cell (sub-)faces.
 *
 * \note This functor actually assumes ghost width is 2.
 * if you really need something else (larger than 2), please
 * refactor.
 *
 * \todo routines like reconstruct_state_2d/3d could probably be
 * moved outside to alleviate this class.
 *
 */
class MusclBlockGodunovUpdateFunctor
{
public:
  //! Tag structure for the 2 stages
  struct Slopes
  {
  }; // stage 1
  struct Fluxes
  {
  }; // stage 2
private:
  using offsets_t = Kokkos::Array<real_t, 3>;
  uint32_t nbTeams; //!< number of thread teams

  using team_policy1_t = Kokkos::TeamPolicy<Slopes, Kokkos::IndexType<int32_t>>;
  using thread1_t = team_policy1_t::member_type;

  using team_policy2_t = Kokkos::TeamPolicy<Fluxes, Kokkos::IndexType<int32_t>>;
  using thread2_t = team_policy2_t::member_type;

  // scratch memory aliases
  //using shared_space = Kokkos::DefaultExecutionSpace::scratch_memory_space;
  //using shared_2d_t  = Kokkos::View<real_t**, shared_space, Kokkos::MemoryUnmanaged>;

public:
  using CellArray = SolverHydroMusclBlock::CellArray;
  using CellIndex = SolverHydroMusclBlock::CellIndex;

  using index_t = int32_t;

  void setNbTeams(uint32_t nbTeams_) { nbTeams = nbTeams_; };

  /**
   * Perform time integration (MUSCL Godunov).
   *
   * \param[in]  lmesh AMR mesh structure
   * \param[in]  params
   * \param[in]  fm field map
   * \param[in]  Ugroup current time step data (conservative variables)
   * \param[out] U2 next time step data (conservative variables)
   * \param[in]  Qgroup primitive variables
   * \param[in]  time step (as cmputed by CFL condition)
   *
   */
  MusclBlockGodunovUpdateFunctor(LightOctree lmesh,
                                 HydroParams params,
                                 id2index_t fm,
                                 blockSize_t blockSizes,
                                 uint32_t ghostWidth,
                                 uint32_t nbOcts,
                                 uint32_t nbOctsPerGroup,
                                 uint32_t iGroup,
                                 DataArrayBlock Ugroup,
                                 DataArrayBlock U,
                                 DataArrayBlock U_ghost,
                                 DataArrayBlock U2,
                                 DataArrayBlock Qgroup,
                                 InterfaceFlags interface_flags,
                                 real_t dt) : lmesh(lmesh),
                                              params(params),
                                              fm(fm),
                                              blockSizes(blockSizes),
                                              ghostWidth(ghostWidth),
                                              nbOcts(nbOcts),
                                              nbOctsPerGroup(nbOctsPerGroup),
                                              iGroup(iGroup),
                                              U(U),
                                              U_ghost(U_ghost),
                                              interface_flags(interface_flags),
                                              dt(dt)
  {

    bx_g = blockSizes[IX] + 2 * (ghostWidth);
    by_g = blockSizes[IY] + 2 * (ghostWidth);
    bz_g = blockSizes[IZ] + 2 * (ghostWidth);

    // here we remove 1 to ghostWidth, only the inner
    // part need to compute limited slopes
    bx1 = blockSizes[IX] + 2 * (ghostWidth - 1);
    by1 = blockSizes[IY] + 2 * (ghostWidth - 1);
    bz1 = blockSizes[IZ] + 2 * (ghostWidth - 1);

    nbCellsPerBlock1 = params.dimType == TWO_D ? bx1 * by1 : bx1 * by1 * bz1;

    const uint32_t &bx = blockSizes[IX];
    const uint32_t &by = blockSizes[IY];
    const uint32_t &bz = blockSizes[IZ];
    nbCellsPerBlock = params.dimType == TWO_D ? bx * by : bx * by * bz;

    this->Ugroup = CellArray(Ugroup, bx_g, by_g, bz_g, fm);
    this->Qgroup = CellArray(Qgroup, bx_g, by_g, bz_g, fm);
    this->U2 = CellArray(U2, bx, by, bz, fm);

    // memory allocation for slopes arrays
    SlopesX = CellArray( DataArrayBlock("SlopesX",
                             Qgroup.extent(0),
                             Qgroup.extent(1),
                             Qgroup.extent(2)), 
                          bx_g, by_g, bz_g, fm);
    SlopesY = CellArray( DataArrayBlock("SlopesY",
                             Qgroup.extent(0),
                             Qgroup.extent(1),
                             Qgroup.extent(2)), 
                          bx_g, by_g, bz_g, fm);
    if (params.dimType == THREE_D)
      SlopesZ = CellArray( DataArrayBlock("SlopesZ",
                               Qgroup.extent(0),
                               Qgroup.extent(1),
                               Qgroup.extent(2)), 
                          bx_g, by_g, bz_g, fm);

    has_gravity = (params.gravity_type != GRAVITY_NONE);

  }; // constructor

  // static method which does it all: create and execute functor
  static void apply(LightOctree lmesh,
                    ConfigMap configMap,
                    HydroParams params,
                    id2index_t fm,
                    blockSize_t blockSizes,
                    uint32_t ghostWidth,
                    uint32_t nbOcts,
                    uint32_t nbOctsPerGroup,
                    uint32_t iGroup,
                    DataArrayBlock Ugroup,
                    DataArrayBlock U,
                    DataArrayBlock U_ghost,
                    DataArrayBlock U2,
                    DataArrayBlock Qgroup,
                    InterfaceFlags interface_flags,
                    real_t dt)
  {

    // instantiate functor
    MusclBlockGodunovUpdateFunctor functor(lmesh, params, fm,
                                           blockSizes, ghostWidth,
                                           nbOcts, nbOctsPerGroup, iGroup,
                                           Ugroup, U, U_ghost, U2,
                                           Qgroup,
                                           interface_flags,
                                           dt);

    uint32_t nbTeams_ = configMap.getInteger("amr", "nbTeams", 16);
    functor.setNbTeams(nbTeams_);

    // create kokkos execution policy for slopes computation
    team_policy1_t policy1(nbTeams_,
                           Kokkos::AUTO() /* team size */);

    // launch computation
    Kokkos::parallel_for("dyablo::muscl::MusclBlockGodunovUpdateFunctor - Slopes",
                         policy1, functor);

    // create kokkos execution policy for fluxes/update computation
    team_policy2_t policy2(nbTeams_,
                           Kokkos::AUTO() /* team size */);

    // launch computation
    Kokkos::parallel_for("dyablo::muscl::MusclBlockGodunovUpdateFunctor - Fluxes/Update",
                         policy2, functor);

  } // apply

  // // ====================================================================
  // // ====================================================================
  // /** 
  //  * Extracts non conformal neighbor states
  //  * 
  //  * \param[in]  iOct index of the current oct in the entire mesh
  //  * \param[in]  i index on dir_x of the current cell in the original block (non ghosted)
  //  * \param[in]  j index on dir_y of the current cell in the original block (non ghosted) 
  //  * \param[in]  dir direction along which neighbors should be retrieved
  //  * \param[in]  face face along which neighbors should be retrieved
  //  * \param[out] q0 first neighboring state to be retrieved
  //  * \param[out] q1 second neighboring state
  //  */
  // KOKKOS_INLINE_FUNCTION
  // void get_non_conformal_neighbors_2d(uint32_t iOct,
  //                                     uint32_t i,
  //                                     uint32_t j,
  //                                     DIR_ID dir,
  //                                     FACE_ID face,
  //                                     HydroState2d &q0,
  //                                     HydroState2d &q1,
  //                                     GravityField &g0,
  //                                     GravityField &g1) const
  // {
  //   const uint32_t &bx = blockSizes[IX];
  //   const uint32_t &by = blockSizes[IY];

  //   LightOctree::offset_t offset = {0,0,0};
  //   offset[dir] = (face==FACE_LEFT) ? -1 : 1;
  //   LightOctree::NeighborList neighbors = lmesh.findNeighbors({iOct,false}, offset);

  //   uint32_t ii, jj; // Coords of the first neighbour
  //   uint8_t iNeigh = 0;

  //   if (dir == DIR_X)
  //   {
  //     ii = bx - i - 1;
  //     jj = j * 2;
  //   }
  //   else
  //   {
  //     jj = by - j - 1;
  //     ii = i * 2;
  //   }

  //   // We go through the two sub-cells
  //   for (uint8_t ip = 0; ip < 2; ++ip)
  //   {
  //     if (dir == DIR_X)
  //     {
  //       jj += ip;
  //       if (jj >= by)
  //       {
  //         iNeigh = 1;
  //         jj -= by;
  //       }
  //     }
  //     else
  //     {
  //       ii += ip;
  //       if (ii >= bx)
  //       {
  //         iNeigh = 1;
  //         ii -= bx;
  //       }
  //     }

  //     uint32_t index_border = ii + bx * jj;
  //     HydroState2d &q = (ip == 0 ? q0 : q1);
  //     GravityField &g = (ip == 0 ? g0 : g1);
  //     HydroState2d u;
  //     if (neighbors[iNeigh].isGhost)
  //     {
  //       u[ID] = U_ghost(index_border, fm[ID], neighbors[iNeigh].iOct);
  //       u[IP] = U_ghost(index_border, fm[IP], neighbors[iNeigh].iOct);
  //       u[IU] = U_ghost(index_border, fm[IU], neighbors[iNeigh].iOct);
  //       u[IV] = U_ghost(index_border, fm[IV], neighbors[iNeigh].iOct);

  //       if (params.gravity_type & GRAVITY_FIELD) {
  //         g[IX] = U_ghost(index_border, fm[IGX], neighbors[iNeigh].iOct);
  //         g[IY] = U_ghost(index_border, fm[IGY], neighbors[iNeigh].iOct);
  //       }
  //     }
  //     else
  //     {
  //       u[ID] = U(index_border, fm[ID], neighbors[iNeigh].iOct);
  //       u[IP] = U(index_border, fm[IP], neighbors[iNeigh].iOct);
  //       u[IU] = U(index_border, fm[IU], neighbors[iNeigh].iOct);
  //       u[IV] = U(index_border, fm[IV], neighbors[iNeigh].iOct);

  //       if (params.gravity_type & GRAVITY_FIELD) {
  //         g[IX] = U(index_border, fm[IGX], neighbors[iNeigh].iOct);
  //         g[IY] = U(index_border, fm[IGY], neighbors[iNeigh].iOct);
  //       }
  //     }

  //     if (params.gravity_type == GRAVITY_CST_SCALAR) {
  //       g[IX] = params.gx;
  //       g[IY] = params.gy;
  //     }

  //     // Converting to primitives
  //     real_t c = 0.0;
  //     computePrimitives(u, &c, q, params);
  //   } // end for ip

  // } // get_non_conformal_neighbors_2d

  // ====================================================================
  // ====================================================================
  /**
   * Gets the gravity field inside a cell of the block
   * 
   * \param[in] index identifies location in the ghosted block
   * \param[in] iOct_local identifies octant
   * 
   */
  KOKKOS_INLINE_FUNCTION
  GravityField 
  get_gravity_field(const CellIndex& iCell) const
  {
    GravityField res{0.0, 0.0, 0.0};
    if (params.gravity_type == GRAVITY_CST_SCALAR) {
      res[IX] = params.gx;
      res[IY] = params.gy;
      if (params.dimType == THREE_D)
        res[IZ] = params.gz;
    }
    else if (params.gravity_type == GRAVITY_CST_FIELD) {
      res[IX] = Ugroup(iCell, IGX);
      res[IY] = Ugroup(iCell, IGY);
      if (params.dimType == THREE_D)
        res[IZ] = Ugroup(iCell, IGZ);
    }

    return res;

  } // get_gravity_field

  // ====================================================================
  // ====================================================================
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

  // ====================================================================
  // ====================================================================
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

  // ====================================================================
  // ====================================================================
  /**
   * Compute primitive variables slopes (dq) for one component from q and its neighbors.
   * 
   * Only slope_type 1 and 2 are supported.
   *
   * \param[in] q scalar value in current cell
   * \param[in] qPlus scalar value in right neighbor 
   * \param[in] qMinus scalar value in left neighbor
   *
   * \return dq limited slope (scalar)
   */
  KOKKOS_INLINE_FUNCTION
  real_t slope_unsplit_scalar(real_t q,
                              real_t qPlus,
                              real_t qMinus) const
  {
    const real_t slope_type = params.settings.slope_type;

    real_t dq = 0;

    if (slope_type == 1 or slope_type == 2)
    {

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

  // ====================================================================
  // ====================================================================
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

  // ====================================================================
  // ====================================================================
  /**
   * Compute slope (vector value using minmod limiter).
   */
  template <class HydroState>
  KOKKOS_INLINE_FUNCTION
  HydroState
  slope_unsplit_hydro(const HydroState &q,
                      const HydroState &qPlus,
                      const HydroState &qMinus) const
  {

    const real_t slope_type = params.settings.slope_type;

    HydroState dq;

    dq[IX] = slope_unsplit_scalar(q[ID], qPlus[ID], qMinus[ID]);
    dq[IP] = slope_unsplit_scalar(q[IP], qPlus[IP], qMinus[IP]);
    dq[IU] = slope_unsplit_scalar(q[IU], qPlus[IU], qMinus[IU]);
    dq[IV] = slope_unsplit_scalar(q[IV], qPlus[IV], qMinus[IV]);
    if (std::is_same<HydroState, HydroState3d>::value)
      dq[IW] = slope_unsplit_scalar(q[IW], qPlus[IW], qMinus[IW]);

    return dq;

  } // slope_unsplit_hydro

  // // ====================================================================
  // // ====================================================================
  // KOKKOS_INLINE_FUNCTION
  // void apply_gravity_prediction(HydroState2d &q, const GravityField &g) const
  // {

  //   q[IU] += 0.5 * dt * g[IX];
  //   q[IV] += 0.5 * dt * g[IY];
  //   if (params.dimType == THREE_D)
  //     q[IW] += 0.5 * dt * g[IZ];

  // } // apply_gravity_prediction

  // // ====================================================================
  // // ====================================================================
  // KOKKOS_INLINE_FUNCTION
  // void apply_gravity_correction(uint32_t iOct_g, uint32_t index_g,
  //                               uint32_t iOct, uint32_t index) const
  // {
  //   if (params.gravity_type == GRAVITY_NONE)
  //     return;

  //   real_t rhoOld = Ugroup(index_g, fm[ID], iOct_g);
  //   real_t rhoNew = fmax(params.settings.smallr, U2(index, fm[ID], iOct));

  //   real_t rhou = U2(index, fm[IU], iOct);
  //   real_t rhov = U2(index, fm[IV], iOct);
  //   real_t rhow = (params.dimType == THREE_D ? U2(index, fm[IW], iOct) : 0.0);

  //   real_t ekin_old = 0.5 * (rhou * rhou + rhov * rhov + rhow * rhow) / rhoNew;

  //   real_t gx, gy, gz;
  //   if (params.gravity_type & GRAVITY_FIELD)
  //   {
  //     gx = Ugroup(index, fm[IGX], iOct_g);
  //     gy = Ugroup(index, fm[IGY], iOct_g);

  //     if (params.dimType == THREE_D)
  //       gz = Ugroup(index_g, fm[IGZ], iOct_g);
  //   }
  //   else {
  //     gx = params.gx;
  //     gy = params.gy;

  //     if (params.dimType == THREE_D)
  //       gz = params.gz;
  //   }

  //   rhou += 0.5 * dt * gx * (rhoOld + rhoNew);
  //   rhov += 0.5 * dt * gy * (rhoOld + rhoNew);
  //   U2(index, fm[IU], iOct) = rhou;
  //   U2(index, fm[IV], iOct) = rhov;

  //   if (params.dimType == THREE_D)
  //   {
  //     rhow += 0.5 * dt * gz * (rhoOld + rhoNew);
  //     U2(index, fm[IW], iOct) = rhow;
  //   }

  //   real_t ekin_new = 0.5 * (rhou * rhou + rhov * rhov + rhow * rhow) / rhoNew;
  //   U2(index, fm[IP], iOct) += (ekin_new - ekin_old);

  // }// apply_gravity_correction

  // // ====================================================================
  // // ====================================================================
  // KOKKOS_INLINE_FUNCTION
  // void apply_gravity_correction_2d(thread2_t member) const
  // {
  //   // iOct must span the range [iGroup*nbOctsPerGroup ,
  //   // (iGroup+1)*nbOctsPerGroup [
  //   uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

  //   // octant id inside the Ugroup data array
  //   uint32_t iOct_local = member.league_rank();

  //   // compute first octant index after current group
  //   uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

  //   const uint32_t &bx = blockSizes[IX];

  //   while (iOct < iOctNextGroup and iOct < nbOcts)
  //   {

  //     Kokkos::parallel_for(
  //         Kokkos::TeamVectorRange(member, nbCellsPerBlock),
  //         KOKKOS_LAMBDA(const int32_t index) {
  //           const uint32_t j = index / bx;
  //           const uint32_t i = index - j * bx;
  //           const uint32_t ig = (i + ghostWidth) + bx_g * (j + ghostWidth);

  //           apply_gravity_correction(iOct_local, ig, iOct, index);
  //         });
  //     iOct += nbTeams;
  //     iOct_local += nbTeams;

  //   }

  // } // apply_gravity_correction_2d

  // // ====================================================================
  // // ====================================================================
  // /**
  //  * Reconstruct an hydro state at a cell border location specified by offsets.
  //  *
  //  * This is equivalent to trace operation in Ramses.
  //  * We just extrapolate primitive variables (at cell center) to border
  //  * using limited slopes.
  //  *
  //  * \note offsets are given in units dx/2, i.e. a vector containing only 1.0 or -1.0
  //  *
  //  * \param[in] q primitive variables at cell center
  //  * \param[in] dqX primitive variables slopes along X
  //  * \param[in] dqY primitive variables slopes along Y
  //  * \param[in] offsets identifies where to reconstruct
  //  * \param[in] dtdx dt divided by dx
  //  * \param[in] dtdy dt divided by dy
  //  *
  //  * \return qr reconstructed state (primitive variables)
  //  */
  // KOKKOS_INLINE_FUNCTION
  // HydroState2d reconstruct_state_2d(const HydroState2d &q,
  //                                   const HydroState2d &dqX,
  //                                   const HydroState2d &dqY,
  //                                   offsets_t offsets,
  //                                   real_t dtdx,
  //                                   real_t dtdy) const
  // {
  //   const double gamma = params.settings.gamma0;
  //   const double smallr = params.settings.smallr;

  //   // retrieve primitive variables in current quadrant
  //   const real_t r = q[ID];
  //   const real_t p = q[IP];
  //   const real_t u = q[IU];
  //   const real_t v = q[IV];

  //   const real_t drx = dqX[ID] * 0.5;
  //   const real_t dpx = dqX[IP] * 0.5;
  //   const real_t dux = dqX[IU] * 0.5;
  //   const real_t dvx = dqX[IV] * 0.5;

  //   const real_t dry = dqY[ID] * 0.5;
  //   const real_t dpy = dqY[IP] * 0.5;
  //   const real_t duy = dqY[IU] * 0.5;
  //   const real_t dvy = dqY[IV] * 0.5;

  //   // source terms (with transverse derivatives)
  //   const real_t sr0 = (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy;
  //   const real_t su0 = (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy;
  //   const real_t sv0 = (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy;
  //   const real_t sp0 = (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy;

  //   // reconstruct state on interface
  //   HydroState2d qr;

  //   qr[ID] = r + sr0 + offsets[IX] * drx + offsets[IY] * dry;
  //   qr[IP] = p + sp0 + offsets[IX] * dpx + offsets[IY] * dpy;
  //   qr[IU] = u + su0 + offsets[IX] * dux + offsets[IY] * duy;
  //   qr[IV] = v + sv0 + offsets[IX] * dvx + offsets[IY] * dvy;
  //   qr[ID] = fmax(smallr, qr[ID]);


  //   return qr;

  // } // reconstruct_state_2d

  // // ====================================================================
  // // ====================================================================
  // /**
  //  * Reconstruct an hydro state at a cell border location specified by offsets.
  //  *
  //  * This is equivalent to trace operation in Ramses.
  //  * We just extrapolate primitive variables (at cell center) to border
  //  * using limited slopes.
  //  *
  //  * \note offsets are given in units dx/2, i.e. a vector containing only 1.0 or -1.0
  //  *
  //  * \param[in] q primitive variables at cell center
  //  * \param[in] dqX primitive variables slopes along X
  //  * \param[in] dqY primitive variables slopes along Y
  //  * \param[in] offsets identifies where to reconstruct
  //  * \param[in] dtdx dt divided by dx
  //  * \param[in] dtdy dt divided by dy
  //  *
  //  * \return qr reconstructed state (primitive variables)
  //  */
  // KOKKOS_INLINE_FUNCTION
  // HydroState2d reconstruct_state_2d(const HydroState2d &q,
  //                                   uint32_t index,
  //                                   uint32_t iOct_local,
  //                                   offsets_t offsets,
  //                                   real_t dtdx,
  //                                   real_t dtdy) const
  // {
  //   const double gamma = params.settings.gamma0;
  //   const double smallr = params.settings.smallr;

  //   // retrieve primitive variables in current quadrant
  //   const real_t r = q[ID];
  //   const real_t p = q[IP];
  //   const real_t u = q[IU];
  //   const real_t v = q[IV];
  //   //const real_t w = 0.0;

  //   const real_t drx = SlopesX(index, fm[ID], iOct_local) * 0.5;
  //   const real_t dpx = SlopesX(index, fm[IP], iOct_local) * 0.5;
  //   const real_t dux = SlopesX(index, fm[IU], iOct_local) * 0.5;
  //   const real_t dvx = SlopesX(index, fm[IV], iOct_local) * 0.5;
  //   //const real_t dwx = 0.0;

  //   const real_t dry = SlopesY(index, fm[ID], iOct_local) * 0.5;
  //   const real_t dpy = SlopesY(index, fm[IP], iOct_local) * 0.5;
  //   const real_t duy = SlopesY(index, fm[IU], iOct_local) * 0.5;
  //   const real_t dvy = SlopesY(index, fm[IV], iOct_local) * 0.5;
  //   //const real_t dwy = 0.0;

  //   // source terms (with transverse derivatives)
  //   const real_t sr0 = (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy;
  //   const real_t su0 = (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy;
  //   const real_t sv0 = (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy;
  //   const real_t sp0 = (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy;

  //   // reconstruct state on interface
  //   HydroState2d qr;

  //   qr[ID] = r + sr0 + offsets[IX] * drx + offsets[IY] * dry;
  //   qr[IP] = p + sp0 + offsets[IX] * dpx + offsets[IY] * dpy;
  //   qr[IU] = u + su0 + offsets[IX] * dux + offsets[IY] * duy;
  //   qr[IV] = v + sv0 + offsets[IX] * dvx + offsets[IY] * dvy;
  //   qr[ID] = fmax(smallr, qr[ID]);

  //   return qr;

  // } // reconstruct_state_2d

  // ====================================================================
  // ====================================================================
  /**
   * Reconstruct an hydro state at a cell border location specified by offsets (3d version).
   *
   * \sa reconstruct_state_2d
   */
  KOKKOS_INLINE_FUNCTION
  HydroState3d reconstruct_state_3d(const HydroState3d& q,
                                    const CellIndex& iCell,
                                    CellIndex::offset_t offsets,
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

  // // ====================================================================
  // // ====================================================================
  // KOKKOS_INLINE_FUNCTION
  // void compute_slopes_2d(thread1_t member) const
  // {

  //   // iOct must span the range [iGroup*nbOctsPerGroup ,
  //   // (iGroup+1)*nbOctsPerGroup [
  //   uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

  //   // octant id inside the Ugroup data array
  //   uint32_t iOct_local = member.league_rank();

  //   // compute first octant index after current group
  //   uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

  //   while (iOct < iOctNextGroup and iOct < nbOcts)
  //   {

  //     /*
  //      * compute limited slopes
  //      */
  //     Kokkos::parallel_for(
  //         Kokkos::TeamVectorRange(member, nbCellsPerBlock1),
  //         KOKKOS_LAMBDA(const int32_t index) {
  //           // convert index to coordinates in ghosted block (minus 1 !)
  //           //index = i + bx1 * j
  //           const int j = index / bx1;
  //           const int i = index - j * bx1;

  //           // corresponding index in the full ghosted block
  //           // i -> i+1
  //           // j -> j+1
  //           const uint32_t ib = (i + 1) + bx_g * (j + 1);

  //           // neighbor along x axis
  //           uint32_t ibp1 = ib + 1;
  //           uint32_t ibm1 = ib - 1;

  //           SlopesX(ib, fm[ID], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[ID], iOct_local);

  //           SlopesX(ib, fm[IP], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[IP], iOct_local);

  //           SlopesX(ib, fm[IU], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[IU], iOct_local);

  //           SlopesX(ib, fm[IV], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[IV], iOct_local);

  //           // neighbor along y axis
  //           ibp1 = ib + bx_g;
  //           ibm1 = ib - bx_g;

  //           SlopesY(ib, fm[ID], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[ID], iOct_local);
  //           SlopesY(ib, fm[IP], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[IP], iOct_local);
  //           SlopesY(ib, fm[IU], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[IU], iOct_local);
  //           SlopesY(ib, fm[IV], iOct_local) =
  //               slope_unsplit_scalar(ib, ibp1, ibm1, fm[IV], iOct_local);

  //           // DEBUG : write into Ugroup
  //           //Ugroup(ib,fm[ID],iOct_local) = slopesX(ib,fm[ID]);
  //         }); // end TeamVectorRange

  //     iOct += nbTeams;
  //     iOct_local += nbTeams;

  //   } // end while iOct < nbOct

  // } // compute_slopes_2d

  // // ====================================================================
  // // ====================================================================
  // KOKKOS_INLINE_FUNCTION
  // void compute_fluxes_and_update_2d_non_conformal(thread2_t member) const
  // {
  //   // iOct must span the range [iGroup*nbOctsPerGroup ,
  //   // (iGroup+1)*nbOctsPerGroup [
  //   uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

  //   // octant id inside the Ugroup data array
  //   uint32_t iOct_local = member.league_rank();

  //   // compute first octant index after current group
  //   uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

  //   const uint32_t &bx = blockSizes[IX];
  //   const uint32_t &by = blockSizes[IY];
  //   const real_t Lx = params.xmax - params.xmin;
  //   const real_t Ly = params.ymax - params.ymin;

  //   while (iOct < iOctNextGroup and iOct < nbOcts)
  //   {
  //     // compute dx / dy
  //     const real_t dx = lmesh.getSize({iOct,false}) * Lx / bx;
  //     const real_t dy = lmesh.getSize({iOct,false}) * Ly / by;

  //     // TODO : Factor the update of U2 in an inline function instea of repeating the same block
  //     // of code again and again

  //     // Conformal interface area
  //     const real_t dSx_c = dy; // Interface when computing x flux is of length dy
  //     const real_t dSy_c = dx;

  //     // Non conformal interface area: divided by the number of neighbours
  //     const real_t dSx_nc = dSx_c * 0.5;
  //     const real_t dSy_nc = dSy_c * 0.5;

  //     // Volume
  //     const real_t dV = dx * dy;

  //     // Scaling for the flux in conformal and non conformal cases
  //     const real_t scale_x_c = dt * dSx_c / dV;
  //     const real_t scale_y_c = dt * dSy_c / dV;
  //     const real_t scale_x_nc = dt * dSx_nc / dV;
  //     const real_t scale_y_nc = dt * dSy_nc / dV;

  //     // We update the cells at the LEFT border if they have non-conformal neighbours
  //     if (interface_flags.isFaceNonConformal(iOct_local, FACE_LEFT))
  //     {
  //       const uint32_t ii = 0;
  //       Kokkos::parallel_for(
  //           Kokkos::TeamVectorRange(member, by),
  //           KOKKOS_LAMBDA(const int32_t jj) {
  //             // Position in the original block
  //             // corresponding index in the full ghosted block
  //             const uint32_t ig = (ii + ghostWidth) + bx_g * (jj + ghostWidth);
  //             GravityField g;

  //             // get current location primitive variables state
  //             HydroState2d qprim = get_prim_variables<HydroState2d>(ig, iOct_local);
              
  //             // applying gravity on the primitive variable
  //             if (has_gravity) {
  //               g = get_gravity_field(ig, iOct_local);
  //               apply_gravity_prediction(qprim, g);
  //             }

  //             // fluxes will be accumulated in qcons
  //             HydroState2d qcons = {0.0, 0.0, 0.0, 0.0};
  //             if (interface_flags.isFaceBigger(iOct_local, FACE_LEFT))
  //             {
  //               // step 1: compute flux (Riemann solver) with centered values
  //               HydroState2d qR = qprim;
  //               HydroState2d qL = get_prim_variables<HydroState2d>(ig - 1, iOct_local);
  //                 if (has_gravity) {
  //                 g = get_gravity_field(ig-1, iOct_local);
  //                 apply_gravity_prediction(qL, g);
  //               }

  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               // step 2: accumulate flux in current cell
  //               qcons += flux * scale_x_c;
  //             }
  //             // If we are bigger than the neighbors we sum two fluxes coming from the small cells
  //             else if (interface_flags.isFaceSmaller(iOct_local, FACE_LEFT))
  //             {
  //               // step 1: get the states of both neighbour cell
  //               HydroState2d qR = qprim;
  //               HydroState2d q0, q1;
  //               GravityField g0, g1;
  //               get_non_conformal_neighbors_2d(iOct, ii, jj, DIR_X, FACE_LEFT, q0, q1, g0, g1);

  //               if (has_gravity) {
  //                 apply_gravity_prediction(q0, g0);
  //                 apply_gravity_prediction(q1, g1);
  //               }

  //               // step 2: solver is called directly on average states, no reconstruction is done
  //               HydroState2d flux_0 = riemann_hydro(q0, qR, params);
  //               HydroState2d flux_1 = riemann_hydro(q1, qR, params);

  //               qcons += flux_0 * scale_x_nc;
  //               qcons += flux_1 * scale_x_nc;
  //             }

  //             // finally, update conservative variable in U2
  //             uint32_t index_non_ghosted = ii + bx * jj;

  //             U2(index_non_ghosted, fm[ID], iOct) += qcons[ID];
  //             U2(index_non_ghosted, fm[IP], iOct) += qcons[IP];
  //             U2(index_non_ghosted, fm[IU], iOct) += qcons[IU];
  //             U2(index_non_ghosted, fm[IV], iOct) += qcons[IV];
  //           });
  //     }

  //     // We update the cells at the RIGHT border if they have non-conformal neighbours
  //     if (interface_flags.isFaceNonConformal(iOct_local, FACE_RIGHT))
  //     {
  //       const uint32_t ii = bx - 1;
  //       Kokkos::parallel_for(
  //           Kokkos::TeamVectorRange(member, by),
  //           KOKKOS_LAMBDA(const int32_t jj) {
  //             // Position in the original block
  //             // corresponding index in the full ghosted block
  //             const uint32_t ig = (ii + ghostWidth) + bx_g * (jj + ghostWidth);

  //             // get current location primitive variables state
  //             HydroState2d qprim = get_prim_variables<HydroState2d>(ig, iOct_local);
  //             GravityField g;
  //             if (has_gravity) {
  //               // applying gravity on the primitive variable
  //               g = get_gravity_field(ig, iOct_local);
  //               apply_gravity_prediction(qprim, g);
  //             }

  //             // fluxes will be accumulated in qcons
  //             HydroState2d qcons = {0.0, 0.0, 0.0, 0.0};
  //             if (interface_flags.isFaceBigger(iOct_local, FACE_RIGHT))
  //             {
  //               // step 1: compute flux (Riemann solver) with centered values
  //               HydroState2d qL = qprim;
  //               HydroState2d qR = get_prim_variables<HydroState2d>(ig + 1, iOct_local);

  //               if (has_gravity) {
  //                 g = get_gravity_field(ig+1, iOct_local);
  //                 apply_gravity_prediction(qR, g);
  //               }

  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               // step 2: accumulate flux in current cell
  //               qcons -= flux * scale_x_c;
  //             }
  //             else if (interface_flags.isFaceSmaller(iOct_local, FACE_RIGHT))
  //             {
  //               // step 1: get the states of both neighbour cells
  //               HydroState2d qL = qprim;
  //               HydroState2d q0, q1;
  //               GravityField g0, g1;
  //               get_non_conformal_neighbors_2d(iOct, ii, jj, DIR_X, FACE_RIGHT, q0, q1, g0, g1);

  //               if (has_gravity) {
  //                 apply_gravity_prediction(q0, g0);
  //                 apply_gravity_prediction(q1, g1);
  //               }

  //               // step 2: solver is called directly on average states, no reconstruction is done
  //               HydroState2d flux_0 = riemann_hydro(qL, q0, params);
  //               HydroState2d flux_1 = riemann_hydro(qL, q1, params);

  //               // step 3: accumulate
  //               qcons -= flux_0 * scale_x_nc;
  //               qcons -= flux_1 * scale_x_nc;
  //             }

  //             // finally, update conservative variable in U2
  //             uint32_t index_non_ghosted = ii + bx * jj;

  //             U2(index_non_ghosted, fm[ID], iOct) += qcons[ID];
  //             U2(index_non_ghosted, fm[IP], iOct) += qcons[IP];
  //             U2(index_non_ghosted, fm[IU], iOct) += qcons[IU];
  //             U2(index_non_ghosted, fm[IV], iOct) += qcons[IV];
  //           });
  //     }

  //     // We update the cells at the BOTTOM border if they have non-conformal neighbours
  //     if (interface_flags.isFaceNonConformal(iOct_local, FACE_BOTTOM))
  //     {
  //       const uint32_t jj = 0;
  //       Kokkos::parallel_for(
  //           Kokkos::TeamVectorRange(member, bx),
  //           KOKKOS_LAMBDA(const int32_t ii) {
  //             // Position in the original block
  //             // corresponding index in the full ghosted block
  //             const uint32_t ig = (ii + ghostWidth) + bx_g * (jj + ghostWidth);

  //             // get current location primitive variables state
  //             HydroState2d qprim = get_prim_variables<HydroState2d>(ig, iOct_local);
  //             GravityField g;

  //             if (has_gravity) {
  //               // applying gravity on the primitive variable
  //               g = get_gravity_field(ig, iOct_local);
  //               apply_gravity_prediction(qprim, g);
  //             }

  //             // fluxes will be accumulated in qcons
  //             HydroState2d qcons = {0.0, 0.0, 0.0, 0.0};

  //             if (interface_flags.isFaceBigger(iOct_local, FACE_BOTTOM))
  //             {
  //               // step 1: Swap u and v in states
  //               HydroState2d qL = get_prim_variables<HydroState2d>(ig - bx_g, iOct_local);
  //               HydroState2d qR = qprim;

  //               if (has_gravity) {
  //                 g = get_gravity_field(ig-bx_g, iOct_local);
  //                 apply_gravity_prediction(qL, g);
  //               }

  //               my_swap(qL[IU], qL[IV]);
  //               my_swap(qR[IU], qR[IV]);

  //               // step 2: compute flux (Riemann solver) with centered values
  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               // step 3: swap back and accumulate flux
  //               my_swap(flux[IU], flux[IV]);
  //               qcons += flux * scale_y_c;
  //             }
  //             else if (interface_flags.isFaceSmaller(iOct_local, FACE_BOTTOM))
  //             {
  //               // step 1: get the states of both neighbour cells
  //               HydroState2d qR = qprim;
  //               HydroState2d q0, q1;
  //               GravityField g0, g1;
  //               get_non_conformal_neighbors_2d(iOct, ii, jj, DIR_Y, FACE_LEFT, q0, q1, g0, g1);

  //               if (has_gravity) {
  //                 apply_gravity_prediction(q0, g0);
  //                 apply_gravity_prediction(q1, g1);
  //               }

  //               // step 2: u and v in states
  //               my_swap(q0[IU], q0[IV]);
  //               my_swap(q1[IU], q1[IV]);
  //               my_swap(qR[IU], qR[IV]);

  //               // step 3: solver is called directly on average states, no reconstruction is done
  //               HydroState2d flux_0 = riemann_hydro(q0, qR, params);
  //               HydroState2d flux_1 = riemann_hydro(q1, qR, params);

  //               // step 4: swap back and accumulate
  //               my_swap(flux_0[IU], flux_0[IV]);
  //               my_swap(flux_1[IU], flux_1[IV]);

  //               qcons += flux_0 * scale_y_nc;
  //               qcons += flux_1 * scale_y_nc;
  //             }

  //             // finally, update conservative variable in U2
  //             uint32_t index_non_ghosted = ii + bx * jj;

  //             U2(index_non_ghosted, fm[ID], iOct) += qcons[ID];
  //             U2(index_non_ghosted, fm[IP], iOct) += qcons[IP];
  //             U2(index_non_ghosted, fm[IU], iOct) += qcons[IU];
  //             U2(index_non_ghosted, fm[IV], iOct) += qcons[IV];
  //           });
  //     }

  //     // We update the cells at the TOP border if they have non-conformal neighbours
  //     if (interface_flags.isFaceNonConformal(iOct_local, FACE_TOP))
  //     {
  //       const uint32_t jj = by - 1;
  //       Kokkos::parallel_for(
  //           Kokkos::TeamVectorRange(member, bx),
  //           KOKKOS_LAMBDA(const int32_t ii) {
  //             // Position in the original block
  //             // corresponding index in the full ghosted block
  //             const uint32_t ig = (ii + ghostWidth) + bx_g * (jj + ghostWidth);

  //             // get current location primitive variables state
  //             HydroState2d qprim = get_prim_variables<HydroState2d>(ig, iOct_local);
  //             GravityField g;

  //             if (has_gravity) {
  //               // applying gravity on the primitive variable
  //               g = get_gravity_field(ig, iOct_local);
  //               apply_gravity_prediction(qprim, g);
  //             }
  //             // fluxes will be accumulated in qcons
  //             HydroState2d qcons = {0.0, 0.0, 0.0, 0.0};

  //             if (interface_flags.isFaceBigger(iOct_local, FACE_TOP))
  //             {
  //               // step 1: Swap u and v in states
  //               HydroState2d qR = get_prim_variables<HydroState2d>(ig + bx_g, iOct_local);
  //               HydroState2d qL = qprim;

  //               if (has_gravity) {
  //                 g = get_gravity_field(ig+bx_g, iOct_local);
  //                 apply_gravity_prediction(qR, g);
  //               }
  //               my_swap(qL[IU], qL[IV]);
  //               my_swap(qR[IU], qR[IV]);

  //               // step 2: compute flux (Riemann solver) with centered values
  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               // step 3: swap back and accumulate flux
  //               my_swap(flux[IU], flux[IV]);
  //               qcons -= flux * scale_y_c;
  //             }
  //             else if (interface_flags.isFaceSmaller(iOct_local, FACE_TOP))
  //             {
  //               // step1: get the states of both neighbour cells
  //               HydroState2d qL = qprim;
  //               HydroState2d q0, q1;
  //               GravityField g0, g1;
  //               get_non_conformal_neighbors_2d(iOct, ii, jj, DIR_Y, FACE_RIGHT, q0, q1, g0, g1);

  //               if (has_gravity) {
  //                 apply_gravity_prediction(q0, g0);
  //                 apply_gravity_prediction(q1, g1);
  //               }

  //               // step 2: swap u and v in states
  //               my_swap(qL[IU], qL[IV]);
  //               my_swap(q0[IU], q0[IV]);
  //               my_swap(q1[IU], q1[IV]);

  //               // step 3 : solver is called directly on average states, no reconstruction is done
  //               HydroState2d flux_0 = riemann_hydro(qL, q0, params);
  //               HydroState2d flux_1 = riemann_hydro(qL, q1, params);

  //               // step 4: swap back and accumulate
  //               my_swap(flux_0[IU], flux_0[IV]);
  //               my_swap(flux_1[IU], flux_1[IV]);

  //               qcons -= flux_0 * scale_y_nc;
  //               qcons -= flux_1 * scale_y_nc;
  //             }

  //             // finally, update conservative variable in U2
  //             uint32_t index_non_ghosted = ii + bx * jj;

  //             U2(index_non_ghosted, fm[ID], iOct) += qcons[ID];
  //             U2(index_non_ghosted, fm[IP], iOct) += qcons[IP];
  //             U2(index_non_ghosted, fm[IU], iOct) += qcons[IU];
  //             U2(index_non_ghosted, fm[IV], iOct) += qcons[IV];
  //           });
  //     }

  //     iOct += nbTeams;
  //     iOct_local += nbTeams;

  //   } // end while iOct < nbOct

  // } // compute_fluxes_and_update_2d_non_conformal

  // // ====================================================================
  // // ====================================================================
  // KOKKOS_INLINE_FUNCTION
  // void compute_fluxes_and_update_2d_conformal(thread2_t member) const
  // {
  //   // iOct must span the range [iGroup*nbOctsPerGroup ,
  //   // (iGroup+1)*nbOctsPerGroup [
  //   uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

  //   // octant id inside the Ugroup data array
  //   uint32_t iOct_local = member.league_rank();

  //   // compute first octant index after current group
  //   uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

  //   const uint32_t &bx = blockSizes[IX];
  //   const uint32_t &by = blockSizes[IY];
  //   const real_t Lx = params.xmax - params.xmin;
  //   const real_t Ly = params.ymax - params.ymin;

  //   while (iOct < iOctNextGroup and iOct < nbOcts)
  //   {

  //     // compute dx / dy
  //     const real_t dx = lmesh.getSize({iOct,false}) * Lx / bx;
  //     const real_t dy = lmesh.getSize({iOct,false}) * Ly / by;

  //     const real_t dtdx = dt / dx;
  //     const real_t dtdy = dt / dy;

  //     /*
  //      * reconstruct states on cells face and update
  //      */
  //     Kokkos::parallel_for(
  //         Kokkos::TeamVectorRange(member, nbCellsPerBlock),
  //         KOKKOS_LAMBDA(const int32_t index) {
  //           // convert index to coordinates in ghosted block (minus 1 !)
  //           //index = i + bx1 * j
  //           const uint32_t j = index / bx;
  //           const uint32_t i = index - j * bx;

  //           // corresponding index in the full ghosted block
  //           // i -> i+1
  //           // j -> j+1
  //           const uint32_t ig = (i + ghostWidth) + bx_g * (j + ghostWidth);

  //           // the following condition makes sure we stay inside
  //           // the inner block
  //           if (/*i >= 0 and*/ i < bx and
  //               /*j >= 0 and*/ j < by)
  //           {
  //             // get current location primitive variables state
  //             HydroState2d qprim = get_prim_variables<HydroState2d>(ig, iOct_local);
  //             GravityField gc = get_gravity_field(ig, iOct_local);
  //             GravityField g;

  //             // fluxes will be accumulated in qcons
  //             HydroState2d qcons = get_cons_variables<HydroState2d>(ig, iOct_local);

  //             auto process_axis = [&]( ComponentIndex3D dir, FACE_ID face)
  //             {
  //               offsets_t offsets = {0.,0.,0.};
  //               int32_t face_sign = (face == FACE_LEFT) ? -1 : 1;
  //               offsets[dir] = -face_sign; 
  //               int32_t ioffset = - ( offsets[IX] + bx_g * offsets[IY] );

  //               // get state in neighbor along dir
  //               HydroState2d qprim_n = get_prim_variables<HydroState2d>(ig + ioffset, iOct_local);

  //               // reconstruct "left/right" state
  //               HydroState2d qout =
  //                   reconstruct_state_2d(qprim_n, ig + ioffset, iOct_local, offsets, dtdx, dtdy);

  //               // step 2 : reconstruct state in current cell (offset is negated compared to other cell)
  //               offsets[IX] = - offsets[IX];
  //               offsets[IY] = - offsets[IY];
  //               offsets[IZ] = - offsets[IZ];
  //               HydroState2d qin = reconstruct_state_2d(qprim, ig, iOct_local, offsets, dtdx, dtdy);

  //               // step 3 : compute gravity
  //               if (has_gravity) {
  //                 apply_gravity_prediction(qin, gc); // Prediction for local cell
  //                 g = get_gravity_field(ig + ioffset, iOct_local);
  //                 apply_gravity_prediction(qout, g); // Prediction for neighbor cell
  //               }

  //               HydroState2d& qL = (face==FACE_LEFT) ? qout : qin;
  //               HydroState2d& qR = (face==FACE_LEFT) ? qin : qout;

  //               if( dir == IY )
  //             {
  //               // swap IU / IV
  //               my_swap(qL[IU], qL[IV]);
  //               my_swap(qR[IU], qR[IV]);
  //               }

  //               // step 4 : compute flux (Riemann solver)
  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               if( dir == IY )
  //               my_swap(flux[IU], flux[IV]);

  //               // step 5 : accumulate flux in current cell
  //               qcons -= flux * ( offsets[IX] * dtdx + offsets[IY] * dtdy ) ;
  //             };

  //             // compute from left face along x dir
  //             if (i > 0 or interface_flags.isFaceConformal(iOct_local, FACE_LEFT))
  //             {
  //               process_axis(IX, FACE_LEFT);
  //             }
  //             // compute flux from right face along x dir
  //             if (i < bx - 1 or interface_flags.isFaceConformal(iOct_local, FACE_RIGHT))
  //             {
  //               process_axis(IX, FACE_RIGHT);
  //             }
  //             // compute flux from left face along y dir
  //             if (j > 0 or interface_flags.isFaceConformal(iOct_local, FACE_BOTTOM))
  //             {
  //               process_axis(IY, FACE_LEFT);
  //             }
  //             // compute flux from right face along y dir
  //             if (j < by - 1 or interface_flags.isFaceConformal(iOct_local, FACE_TOP))
  //             {
  //               process_axis(IY, FACE_RIGHT);
  //             }

  //             // lastly update conservative variable in U2
  //             uint32_t index_non_ghosted = i + bx * j; //(i-1) + bx * (j-1);

  //             U2(index_non_ghosted, fm[ID], iOct) = qcons[ID];
  //             U2(index_non_ghosted, fm[IP], iOct) = qcons[IP];
  //             U2(index_non_ghosted, fm[IU], iOct) = qcons[IU];
  //             U2(index_non_ghosted, fm[IV], iOct) = qcons[IV];

  //           } // end if inside inner block
  //         }); // end TeamVectorRange

  //     iOct += nbTeams;
  //     iOct_local += nbTeams;

  //   } // end while iOct < nbOct

  // } // compute_fluxes_and_update_2d_conformal

  // // ====================================================================
  // // ====================================================================
  // KOKKOS_INLINE_FUNCTION
  // void compute_fluxes_and_update_2d_non_conservative(thread2_t member) const
  // {
  //   // iOct must span the range [iGroup*nbOctsPerGroup ,
  //   // (iGroup+1)*nbOctsPerGroup [
  //   uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

  //   // octant id inside the Ugroup data array
  //   uint32_t iOct_local = member.league_rank();

  //   // compute first octant index after current group
  //   uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

  //   const uint32_t &bx = blockSizes[IX];
  //   const uint32_t &by = blockSizes[IY];

  //   while (iOct < iOctNextGroup and iOct < nbOcts)
  //   {

  //     // compute dx / dy
  //     const real_t dx = (iOct < nbOcts) ? lmesh.getSize({iOct,false}) / bx : 1.0;
  //     const real_t dy = (iOct < nbOcts) ? lmesh.getSize({iOct,false}) / by : 1.0;

  //     const real_t dtdx = dt / dx;
  //     const real_t dtdy = dt / dy;

  //     /*
  //      * reconstruct states on cells face and update
  //      */
  //     Kokkos::parallel_for(
  //         Kokkos::TeamVectorRange(member, nbCellsPerBlock1),
  //         KOKKOS_LAMBDA(const int32_t index) {
  //           // convert index to coordinates in ghosted block (minus 1 !)
  //           //index = i + bx1 * j
  //           const int j = index / bx1;
  //           const int i = index - j * bx1;

  //           // corresponding index in the full ghosted block
  //           // i -> i+1
  //           // j -> j+1
  //           const uint32_t ig = (i + 1) + bx_g * (j + 1);

  //           // the following condition makes sure we stay inside
  //           // the inner block
  //           if (i > 0 and i < bx1 - 1 and
  //               j > 0 and j < by1 - 1)
  //           {
  //             // get current location primitive variables state
  //             HydroState2d qprim = get_prim_variables<HydroState2d>(ig, iOct_local);

  //             // fluxes will be accumulated in qcons
  //             HydroState2d qcons = get_cons_variables<HydroState2d>(ig, iOct_local);

  //            /*
  //             * compute from left face along x dir
  //             */
  //             {
  //               // step 1 : reconstruct state in the left neighbor

  //               // get state in neighbor along X
  //               HydroState2d qprim_n = get_prim_variables<HydroState2d>(ig - 1, iOct_local);

  //               //
  //               offsets_t offsets = {1.0, 0.0, 0.0};

  //               // reconstruct state in left neighbor
  //               HydroState2d qL = reconstruct_state_2d(qprim_n, ig - 1, iOct_local, offsets, dtdx, dtdy);

  //               // step 2 : reconstruct state in current cell
  //               offsets = {-1.0, 0.0, 0.0};

  //               HydroState2d qR = reconstruct_state_2d(qprim, ig, iOct_local, offsets, dtdx, dtdy);

  //               // step 3 : compute flux (Riemann solver)
  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               // step 4 : accumulate flux in current cell
  //               qcons += flux * dtdx;
  //             }

  //             /*
  //              * compute flux from right face along x dir
  //              */
  //             {
  //               // step 1 : reconstruct state in the left neighbor

  //               // get state in neighbor along X
  //               HydroState2d qprim_n = get_prim_variables<HydroState2d>(ig + 1, iOct_local);

  //               //
  //               offsets_t offsets = {-1.0, 0.0, 0.0};

  //               // reconstruct state in right neighbor
  //               HydroState2d qR = reconstruct_state_2d(qprim_n, ig + 1, iOct_local, offsets, dtdx, dtdy);

  //               // step 2 : reconstruct state in current cell
  //               offsets = {1.0, 0.0, 0.0};

  //               HydroState2d qL = reconstruct_state_2d(qprim, ig, iOct_local, offsets, dtdx, dtdy);

  //               // step 3 : compute flux (Riemann solver)
  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               // step 4 : accumulate flux in current cell
  //               qcons -= flux * dtdx;
  //             }

  //             /*
  //              * compute flux from left face along y dir
  //              */
  //             {
  //               // step 1 : reconstruct state in the left neighbor

  //               // get state in neighbor along X
  //               HydroState2d qprim_n = get_prim_variables<HydroState2d>(ig - bx_g, iOct_local);

  //               //
  //               offsets_t offsets = {0.0, 1.0, 0.0};

  //               // reconstruct "left" state
  //               HydroState2d qL = reconstruct_state_2d(qprim_n, ig - bx_g, iOct_local, offsets, dtdx, dtdy);

  //               // step 2 : reconstruct state in current cell
  //               offsets = {0.0, -1.0, 0.0};

  //               HydroState2d qR = reconstruct_state_2d(qprim, ig, iOct_local, offsets, dtdx, dtdy);

  //               // swap IU / IV
  //               my_swap(qL[IU], qL[IV]);
  //               my_swap(qR[IU], qR[IV]);

  //               // step 3 : compute flux (Riemann solver)
  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               my_swap(flux[IU], flux[IV]);

  //               // step 4 : accumulate flux in current cell
  //               qcons += flux * dtdy;
  //             }

  //             /*
  //              * compute flux from right face along y dir
  //              */
  //             {
  //               // step 1 : reconstruct state in the left neighbor

  //               // get state in neighbor along X
  //               HydroState2d qprim_n = get_prim_variables<HydroState2d>(ig + bx_g, iOct_local);

  //               //
  //               offsets_t offsets = {0.0, -1.0, 0.0};

  //               // reconstruct "left" state
  //               HydroState2d qR = reconstruct_state_2d(qprim_n, ig + bx_g, iOct_local, offsets, dtdx, dtdy);

  //               // step 2 : reconstruct state in current cell
  //               offsets = {0.0, 1.0, 0.0};

  //               HydroState2d qL = reconstruct_state_2d(qprim, ig, iOct_local, offsets, dtdx, dtdy);

  //               // swap IU / IV
  //               my_swap(qL[IU], qL[IV]);
  //               my_swap(qR[IU], qR[IV]);

  //               // step 3 : compute flux (Riemann solver)
  //               HydroState2d flux = riemann_hydro(qL, qR, params);

  //               my_swap(flux[IU], flux[IV]);

  //               // step 4 : accumulate flux in current cell
  //               qcons -= flux * dtdy;
  //             }

  //             // lastly update conservative variable in U2
  //             uint32_t index_non_ghosted = (i - 1) + bx * (j - 1);

  //             U2(index_non_ghosted, fm[ID], iOct) = qcons[ID];
  //             U2(index_non_ghosted, fm[IP], iOct) = qcons[IP];
  //             U2(index_non_ghosted, fm[IU], iOct) = qcons[IU];
  //             U2(index_non_ghosted, fm[IV], iOct) = qcons[IV];

  //           } // end if inside inner block
  //         }); // end TeamVectorRange

  //     iOct += nbTeams;
  //     iOct_local += nbTeams;

  //   } // end while iOct < nbOct

  // } // compute_fluxes_and_update_2d_non_conservative

  // ====================================================================
  // ====================================================================
  KOKKOS_INLINE_FUNCTION
  void compute_fluxes_and_update_2d(thread2_t member) const
  {
    assert(false);

    // if (params.updateType == UPDATE_CONSERVATIVE_SUM)
    // {
    //   compute_fluxes_and_update_2d_conformal(member);
    //   compute_fluxes_and_update_2d_non_conformal(member);
    // }
    // else
    // {
    //   compute_fluxes_and_update_2d_non_conservative(member);
    // }

    // if (has_gravity) {
    //   apply_gravity_correction_2d(member);
    // }
  } // compute_fluxes_and_update_2d

  // ====================================================================
  // ====================================================================
  KOKKOS_INLINE_FUNCTION
  void compute_slopes_3d(thread1_t member) const
  {

    // iOct must span the range [iGroup*nbOctsPerGroup ,
    // (iGroup+1)*nbOctsPerGroup [
    uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

    // octant id inside the Ugroup data array
    uint32_t iOct_local = member.league_rank();

    // compute first octant index after current group
    uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

    while (iOct < iOctNextGroup and iOct < nbOcts)
    {

      /*
       * compute limited slopes
       */
      Kokkos::parallel_for(
          Kokkos::TeamVectorRange(member, nbCellsPerBlock1),
          KOKKOS_LAMBDA(const int32_t index) {
            // convert index to coordinates in ghosted block (minus 1 !)
            //index = i + bx1 * j + bx1 * by1 * k
            const int k = index / (bx1*by1);
            const int j = (index - k*bx1*by1 )/ bx1;
            const int i = index - j * bx1 - k*bx1*by1 ;

            // corresponding index in the full ghosted block
            // i -> i+1
            // j -> j+1
            const uint32_t ib_index = (i + 1) + bx_g * (j + 1) + by_g * bx_g  *( k + 1 );

            CellIndex ib{iOct_local, ib_index, bx_g, by_g, bz_g};

            // neighbor along x axis
            //uint32_t ibp1 = ib + 1;
            //uint32_t ibm1 = ib - 1;
            CellIndex ibp1 = ib + CellIndex::offset_t{ 1, 0, 0};
            CellIndex ibm1 = ib + CellIndex::offset_t{-1, 0, 0};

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
            //ibp1 = ib + bx_g;
            //ibm1 = ib - bx_g;
            ibp1 = ib + CellIndex::offset_t{0, 1, 0};
            ibm1 = ib + CellIndex::offset_t{0,-1, 0};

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

            // neighbor along y axis
            ibp1 = ib + CellIndex::offset_t{0,0, 1};
            ibm1 = ib + CellIndex::offset_t{0,0,-1};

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

            // DEBUG : write into Ugroup
            //Ugroup(ib,fm[ID],iOct_local) = slopesX(ib,fm[ID]);
          }); // end TeamVectorRange

      iOct += nbTeams;
      iOct_local += nbTeams; 

    } // end while iOct < nbOct
  } // compute_slopes_3d

  // ====================================================================
  // ====================================================================
  KOKKOS_INLINE_FUNCTION
  void compute_fluxes_and_update_3d_conformal(thread2_t member) const
  {
    // iOct must span the range [iGroup*nbOctsPerGroup ,
    // (iGroup+1)*nbOctsPerGroup [
    uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

    // octant id inside the Ugroup data array
    uint32_t iOct_local = member.league_rank();

    // compute first octant index after current group
    uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

    const uint32_t &bx = blockSizes[IX];
    const uint32_t &by = blockSizes[IY];
    const uint32_t &bz = blockSizes[IZ];
    const real_t Lx = params.xmax - params.xmin;
    const real_t Ly = params.ymax - params.ymin;
    const real_t Lz = params.zmax - params.zmin;

    while (iOct < iOctNextGroup and iOct < nbOcts)
    {
      // compute dx / dy
      const real_t dx = lmesh.getSize({iOct,false}) * Lx / bx;
      const real_t dy = lmesh.getSize({iOct,false}) * Ly / by;
      const real_t dz = lmesh.getSize({iOct,false}) * Lz / bz;

      const real_t dtdx = dt / dx;
      const real_t dtdy = dt / dy;
      const real_t dtdz = dt / dz;

      /*
       * reconstruct states on cells face and update
       */
      Kokkos::parallel_for(
          Kokkos::TeamVectorRange(member, nbCellsPerBlock),
          KOKKOS_LAMBDA(const int32_t index) {
            // convert index to coordinates in ghosted block (minus 1 !)
            //index = i + bx * j + bx * by * k
            const uint32_t k = index / (bx*by);
            const uint32_t j = (index - k*bx*by) / bx;
            const uint32_t i = index - k*bx*by - j*bx;

            // corresponding index in the full ghosted block
            // i -> i+1
            // j -> j+1
            const uint32_t ig = (i + ghostWidth) + bx_g * (j + ghostWidth) + bx_g * by_g * (k + ghostWidth);

            // the following condition makes sure we stay inside
            // the inner block
            if (/*i >= 0 and*/ i < bx and
                /*j >= 0 and*/ j < by and
                /*k >= 0 and*/ k < bz )
            {
              CellIndex iCell = {iOct_local, ig, bx_g, by_g, bz_g};

              // get current location primitive variables state
              HydroState3d qprim = get_prim_variables<HydroState3d>(iCell);
              GravityField gc = get_gravity_field(iCell);
              GravityField g;

              // fluxes will be accumulated in qcons
              HydroState3d qcons = get_cons_variables<HydroState3d>(iCell);

              auto process_axis = [&]( ComponentIndex3D dir, FACE_ID face)
              {
                CellIndex::offset_t offsets = {0,0,0};
                int32_t face_sign = (face == FACE_LEFT) ? -1 : 1;
                offsets[dir] = face_sign; 

                //int32_t ioffset = - ( offsets[IX] + bx_g * offsets[IY] + bx_g*by_g*offsets[IZ] );
                
                CellIndex iCell_neighbor = iCell + offsets;

                // get state in neighbor along dir
                HydroState3d qprim_n = get_prim_variables<HydroState3d>(iCell_neighbor);

                // reconstruct "left/right" state (offset is negated compared to other cell)
                CellIndex::offset_t reconstruct_offset_out = {(int8_t)(-offsets[IX]), 
                                                              (int8_t)(-offsets[IY]), 
                                                              (int8_t)(-offsets[IZ])};
                HydroState3d qout =
                    reconstruct_state_3d(qprim_n, iCell_neighbor, reconstruct_offset_out, dtdx, dtdy, dtdz);

                // step 2 : reconstruct state in current cell 
                HydroState3d qin = reconstruct_state_3d(qprim, iCell, offsets, dtdx, dtdy, dtdz);

                // step 3 : compute gravity
                if (has_gravity) {
                  assert(false); // 3d gravity not implemented
                  //apply_gravity_prediction(qin, gc); // Prediction for local cell
                  //g = get_gravity_field(ig + ioffset, iOct_local);
                  //apply_gravity_prediction(qout, g); // Prediction for neighbor cell
                }

                HydroState3d& qL = (face==FACE_LEFT) ? qout : qin;
                HydroState3d& qR = (face==FACE_LEFT) ? qin : qout;

                VarIndex swap_component = (dir==IX) ? IU : (dir==IY) ? IV : IW;

                // riemann solver along Y or Z direction requires to 
                // swap velocity components
                swap(qL[IU], qL[swap_component]);
                swap(qR[IU], qR[swap_component]);

                // step 4 : compute flux (Riemann solver)
                HydroState3d flux = riemann_hydro(qL, qR, params);

                swap(flux[IU], flux[swap_component]);

                // step 5 : accumulate flux in current cell
                qcons -= flux * ( offsets[IX] * dtdx + offsets[IY] * dtdy + offsets[IZ] * dtdz ) ;
              };

              // compute from left face along x dir
              if (i > 0 or interface_flags.isFaceConformal(iOct_local, FACE_LEFT))
              {
                process_axis(IX, FACE_LEFT);
              }
              // compute flux from right face along x dir
              if (i < bx - 1 or interface_flags.isFaceConformal(iOct_local, FACE_RIGHT))
              {
                process_axis(IX, FACE_RIGHT);
              }
              // compute flux from left face along y dir
              if (j > 0 or interface_flags.isFaceConformal(iOct_local, FACE_BOTTOM))
              {
                process_axis(IY, FACE_LEFT);
              }
              // compute flux from right face along y dir
              if (j < by - 1 or interface_flags.isFaceConformal(iOct_local, FACE_TOP))
              {
                process_axis(IY, FACE_RIGHT);
              }
              // compute flux from left face along y dir
              if (k > 0 or interface_flags.isFaceConformal(iOct_local, FACE_REAR))
              {
                process_axis(IZ, FACE_LEFT);
              }
              // compute flux from right face along y dir
              if (k < bz - 1 or interface_flags.isFaceConformal(iOct_local, FACE_FRONT))
              {
                process_axis(IZ, FACE_RIGHT);
              }

              // lastly update conservative variable in U2
              uint32_t index_non_ghosted = i + bx * j + bx*by *k; //(i-1) + bx * (j-1);

              CellIndex iCell_non_ghosted = {iOct, index_non_ghosted, bx, by, bz};
              U2( iCell_non_ghosted, ID ) = qcons[ID];
              U2( iCell_non_ghosted, IP ) = qcons[IP];
              U2( iCell_non_ghosted, IU ) = qcons[IU];
              U2( iCell_non_ghosted, IV ) = qcons[IV];
              U2( iCell_non_ghosted, IW ) = qcons[IW];

            } // end if inside inner block
          }); // end TeamVectorRange

      iOct += nbTeams;
      iOct_local += nbTeams;

    } // end while iOct < nbOct

  } // compute_fluxes_and_update_3d_conformal

  // ====================================================================
  // ====================================================================
  KOKKOS_INLINE_FUNCTION
  void compute_fluxes_and_update_3d(thread2_t member) const
  {
    if (params.updateType == UPDATE_CONSERVATIVE_SUM)
    {
      //assert("3D : work in progress");
      compute_fluxes_and_update_3d_conformal(member);
      //compute_fluxes_and_update_3d_non_conformal(member);
    }
    else
    {
      assert("non conservative not implemented in 3D");
      //compute_fluxes_and_update_3d_non_conservative(member);
    }

    if (has_gravity) {
      assert("Gravity not implemented in 3D");
      //apply_gravity_correction_2d(member);
    }
  } // compute_fluxes_and_update_3d

  // ====================================================================
  // ====================================================================
  KOKKOS_INLINE_FUNCTION
  void operator()(const Slopes &, thread1_t member) const
  {

    if (this->params.dimType == TWO_D)
      assert(false);
      //compute_slopes_2d(member);

    else if (this->params.dimType == THREE_D)
      compute_slopes_3d(member);

  } // operator () - slopes

  // ====================================================================
  // ====================================================================
  KOKKOS_INLINE_FUNCTION
  void operator()(const Fluxes &, thread2_t member) const
  {

    if (this->params.dimType == TWO_D)
      compute_fluxes_and_update_2d(member);

    else if (this->params.dimType == THREE_D)
      compute_fluxes_and_update_3d(member);

  } // operator () - fluxes and update

  //! bitpit/PABLO amr mesh object
  LightOctree lmesh;

  //! general parameters
  HydroParams params;

  //! field manager
  id2index_t fm;

  //! block sizes (no ghost)
  blockSize_t blockSizes;

  //! blockSizes with ghost
  uint32_t bx_g;
  uint32_t by_g;
  uint32_t bz_g;

  //! blockSizes with one ghost cell
  int32_t bx1;
  int32_t by1;
  int32_t bz1;

  //! ghost width
  uint32_t ghostWidth;

  //! total number of octants in current MPI process
  uint32_t nbOcts;

  //! number of octant per group
  uint32_t nbOctsPerGroup;

  //! number of cells per block (used for conservative update)
  uint32_t nbCellsPerBlock;

  //! number of cells per block (used for slopes computations)
  uint32_t nbCellsPerBlock1;

  //! integer which identifies a group of octants
  uint32_t iGroup;

  //! user data for the ith group of octants
  CellArray Ugroup;

  //! user data for the entire mesh
  DataArrayBlock U;

  //! user data for the neighbours
  DataArrayBlock U_ghost;

  //! user data for the entire mesh at the end of time step
  CellArray U2;

  //! user data (primitive variables) for the ith group of octants
  CellArray Qgroup;

  //! flags at interface for 2:1 ratio
  InterfaceFlags interface_flags;

  //! time step
  real_t dt;

  //! slopes along x for current group
  CellArray SlopesX;

  //! slopes along y for current group
  CellArray SlopesY;

  //! slopes along z for current group
  CellArray SlopesZ;

  //! should we calculate gravity ?
  bool has_gravity;

}; // MusclBlockGodunovUpdateFunctor

} // namespace muscl_block

} // namespace dyablo

#endif // MUSCL_BLOCK_GODUNOV_UPDATE_HYDRO_FUNCTOR_H_
