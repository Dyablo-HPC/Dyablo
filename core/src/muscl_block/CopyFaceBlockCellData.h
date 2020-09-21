/**
 * \file CopyFaceBlockCellData.h
 * \author Pierre Kestener
 */
#ifndef COPY_FACE_BLOCK_CELL_DATA_FUNCTOR_H_
#define COPY_FACE_BLOCK_CELL_DATA_FUNCTOR_H_

#include "shared/FieldManager.h"
#include "shared/kokkos_shared.h"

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
 * For each oct of a group of octs, fill all faces of the block data associated to octant.
 *
 * e.g. right face ("o" symbol) of the 3x3 block (on the left) is copied into a 5x5 block (with ghost, left face)
 *  
 *            . . . . . 
 * x x o      o x x x . 
 * x x o  ==> o x x x . 
 * x x o      o x x x .
 *            . . . . .
 *
 * The main difficulty here is to deploy the entire combinatorics of
 * geometrical possibilities in terms of 
 * - size of neighbor octant, i.e.
 *   is neighbor octant small, same size or larger thant current octant,
 * - direction : face along X, Y or Z behave slightly differently, need to
 *   efficiently take symetries into account
 * - 2d/3d
 *
 * So we need to be careful, have good testing code.
 * See file test_CopyGhostBlockCellData.cpp
 *
 * \note As always use the nested parallelism strategy:
 * - loop over octants              parallelized with Team policy,
 * - loop over cells inside a block paralellized with ThreadVectorRange policy.
 *
 *
 * In reality, to simplify things, we assume block sizes are even integers (TBC, maybe no needed).
 * (Odd integers are taken into account during interpolation)
 * 
 * \sa functor CopyInnerBlockCellDataFunctor
 *
 */
class CopyFaceBlockCellDataFunctor
{

private:
  uint32_t nbTeams; //!< number of thread teams
  
public:
  using index_t = int32_t;
  using team_policy_t = Kokkos::TeamPolicy<Kokkos::IndexType<index_t>>;
  using thread_t = team_policy_t::member_type;

  void setNbTeams(uint32_t nbTeams_) { nbTeams = nbTeams_; };

  /**
   * enum used to identify the relative position of an octant
   * versus a face neighbor octant of larger or smaller size.
   *
   * In 2d, only 2 possibilities
   * In 3d, there are 4 possibilities
   * 
   * \note This is a bit mask. 
   * This is used in get_relative_position : NEIGH_POS_01 | NEIGH_POS_10 == NEIGH_POS_11 
   * This is used in fill_ghost_face_larger_size : (NEIGH_POS_01 & NEIGH_POS_11) == (NEIGH_POS_01 & NEIGH_POS_01) != 0
   * //TODO Make this more abstract
   */
  enum NEIGH_LOC : uint8_t
  {
    NEIGH_POS_00 = 0,
    NEIGH_POS_01 = 1,
    NEIGH_POS_10 = 2,
    NEIGH_POS_11 = 3
  };

  enum NEIGH_SIZE : uint8_t
  {
    NEIGH_IS_SMALLER   = 0,
    NEIGH_IS_LARGER    = 1,
    NEIGH_IS_SAME_SIZE = 2
  };

  /**
   *
   * \param[in] pmesh the main PABLO data structure with AMR connectivity information
   * \param[in] params hydrodynamics parameters (geometry, ...)
   * \param[in] fm field manager to access applicative/hydrodynamics variables
   * \param[in] blockSizes x,y,z sizes of block of data per octant (no ghost)
   * \param[in] ghostWidth number (width) of ghost cell arround block
   * \param[in] number of octants per group
   * \param[in] U conservative variables - global block array data (no ghost)
   * \param[in] Ughost same as U but for MPI ghost octants
   * \param[out] Ugroup conservative var of a group of octants (block data with
   *             ghosts) to be used later in application / numerical scheme
   * \param[in] iGroup identify the group of octant we want to copy
   *
   * We probably could avoid passing a HydroParams object. // Refactor me ?
   *
   */
  CopyFaceBlockCellDataFunctor(std::shared_ptr<AMRmesh> pmesh,
                               HydroParams params,
                               id2index_t fm,
                               blockSize_t blockSizes, 
                               uint32_t ghostWidth,
                               uint32_t nbOctsPerGroup,
                               DataArrayBlock U,
                               DataArrayBlock U_ghost,
                               DataArrayBlock Ugroup,
                               uint32_t iGroup,
                               FlagArrayBlock Interface_flags) :
    pmesh(pmesh), params(params), 
    fm(fm), blockSizes(blockSizes), 
    ghostWidth(ghostWidth),
    nbOctsPerGroup(nbOctsPerGroup), 
    U(U), 
    U_ghost(U_ghost),
    Ugroup(Ugroup), 
    iGroup(iGroup),
    Interface_flags(Interface_flags)
  {

    // in 2d, bz and bz_g are not used

    bx_g = blockSizes[IX] + 2 * ghostWidth;
    by_g = blockSizes[IY] + 2 * ghostWidth;
    bz_g = blockSizes[IZ] + 2 * ghostWidth;

    // Gravity
    copy_gravity = (params.gravity_type & GRAVITY_FIELD);
    ndim = (params.dimType == THREE_D ? 3 : 2);
  };

  // static method which does it all: create and execute functor
  static void apply(std::shared_ptr<AMRmesh> pmesh,
                    ConfigMap configMap, 
                    HydroParams params, 
                    id2index_t fm,
                    blockSize_t blockSizes,
                    uint32_t ghostWidth,
                    uint32_t nbOctsPerGroup,
                    DataArrayBlock U,
                    DataArrayBlock U_ghost,
                    DataArrayBlock Ugroup,
                    uint32_t iGroup,
                    FlagArrayBlock Interface_flags)
  {

    CopyFaceBlockCellDataFunctor functor(pmesh, params, fm, 
                                         blockSizes, ghostWidth,
                                         nbOctsPerGroup, 
                                         U, U_ghost, Ugroup,
                                         iGroup,
                                         Interface_flags);

    /*
     * using kokkos team execution policy
     */
    uint32_t nbTeams_ = configMap.getInteger("amr", "nbTeams", 16);
    functor.setNbTeams(nbTeams_);

    // create execution policy
    team_policy_t policy(nbTeams_,
                         Kokkos::AUTO() /* team size chosen by kokkos */);
    
    // launch computation (parallel kernel)
    Kokkos::parallel_for("dyablo::muscl_block::CopyFaceBlockCellDataFunctor",
                         policy, functor);
  }
  
  // ==============================================================
  // ==============================================================
  /**
   * Identifies situations like this (assuming neighbor octant is on the left,
   * and current octant on the right) :
   *
   * \return either NEIGH_POS_00, NEIGH_POS_01, NEIGH_POS_10, NEIGH_POS_00 (see below)
   *
   * Algorithm to evaluate realtive position (see drawings below)
   * just consists in comparing YZ, XZ or XY coordinate of the lower
   * left corner of current octant and neighbor octant.
   * Rightmost bit is the coordinate in the "smallest" dimension (X<Y<Z)
   *
   * ============================================ 
   * E.g. when dir = DIR_Z and face = FACE_RIGHT/FACE_LEFT :
   *    ______         ______   
   *   |      |       |//|   |  
   *   |__    |   or  |//|   |  
   *   |//|   |       |      |
   *   |//|___|       |______|
   * NEIGH_POS_00   NEIGH_POS_10 
   *    ______         ______   
   *   |      |       |   |//|  
   *   |      |   or  |   |//| 
   *   |   |//|       |      |
   *   |   |//|       |______|
   * NEIGH_POS_01   NEIGH_POS_11 
   * 
   * ============================================
   * assuming neighbor octant is LARGER than current octant 
   * E.g. when dir = DIR_X and face = FACE_LEFT :
   *
   * NEIGH_POS_x0          NEIGH_POS_x1
   *  ______               ______    __
   * |      |             |      |  |  |
   * |      |   __    or  |      |  |__|
   * |      |  |  |       |      |
   * |______|  |__|       |______|
   * 
   * ============================================
   * assuming neighbor octant is LARGER than current octant
   * E.g. when dir = DIR_Y and face = FACE_LEFT (i.e. over):
   *
   * NEIGH_POS_x0          NEIGH_POS_x1
   *  ______               ______ 
   * |      |             |      |
   * |      |         or  |      |
   * |      |             |      |
   * |______|             |______|
   *  __                       __
   * |  |                     |  |
   * |__|                     |__|
   * 
   * 
   * ============================================
   * assuming neighbor octant is SMALLER than current octant
   * E.g. when dir = DIR_X and face = FACE_LEFT :
   *
   * NEIGH_POS_x0          NEIGH_POS_x1
   *        ______        __    ______   
   *       |      |      |  |  |      |
   *  __   |      |   or |__|  |      |
   * |  |  |      |            |      |
   * |__|  |______|            |______|
   *
   * In 2D, the only 2 possibilities are NEIGH_POS_00 and NEIGH_POS_01
   * 
   * \note Please note that the "if" branches are not divergent,
   * all threads in a given team always follow the same
   * branch.
   *
   * \param[in] iOct octant id of current current octant
   * \param[in] iOct_neigh octant id of current neighbor octant
   * \param[in] is_ghost true if neighbor is ghost octant
   * \param[in] dir identifies the direction of the interface
   * \param[in] face identifies the face (left or right)
   * \param[in] neigh_size give information about neighbor octant (smaller, same size or larger)
   */
  template <int ndim>  
  KOKKOS_INLINE_FUNCTION
  NEIGH_LOC get_relative_position(uint32_t iOct,
                                     uint32_t iOct_neigh,
                                     bool     is_ghost,
                                     DIR_ID   dir,
                                     FACE_ID  face,
                                     NEIGH_SIZE neigh_size) const
  {

    // default value
    NEIGH_LOC res = NEIGH_POS_00;

    // the following is a bit dirty, because current PABLO does not allow
    // the user to probe logical coordinates (integer), only physical
    // coordinates (double)

    // Compute neighbor position from 2D coordinates (projected perpendicular to the "dir" direction)
    // curX, curX coordinates of the current octant
    // neighX, neighY coordinates of the neighbor octant
    auto XYpos = [neigh_size](real_t curX, real_t curY, real_t neighX, real_t neighY)
    {
      NEIGH_LOC res = NEIGH_POS_00;

       if ( (neigh_size == NEIGH_IS_LARGER  and (neighX < curX) ) ||
            (neigh_size == NEIGH_IS_SMALLER and (neighX > curX) )  )
          res = static_cast<NEIGH_LOC>(res | NEIGH_POS_01);

      if( ndim == 3 )
      {
        if ( (neigh_size == NEIGH_IS_LARGER  and (neighY < curY) ) ||
             (neigh_size == NEIGH_IS_SMALLER and (neighY > curY) )  )
          res = static_cast<NEIGH_LOC>(res | NEIGH_POS_10);
      } 

      return res;
    };

    if (dir == DIR_X)
    {
      res = XYpos(pmesh->getY(iOct), pmesh->getZ(iOct), 
                  is_ghost ?  pmesh->getYghost(iOct_neigh) : 
                              pmesh->getY     (iOct_neigh),
                  is_ghost ?  pmesh->getZghost(iOct_neigh) : 
                              pmesh->getZ     (iOct_neigh)  );
    }
    else if (dir == DIR_Y)
    {
      res = XYpos(pmesh->getX(iOct), pmesh->getZ(iOct), 
                  is_ghost ?  pmesh->getXghost(iOct_neigh) : 
                              pmesh->getX     (iOct_neigh),
                  is_ghost ?  pmesh->getZghost(iOct_neigh) : 
                              pmesh->getZ     (iOct_neigh)  );
    }
    else if (dir == DIR_Z)
    {
      res = XYpos(pmesh->getX(iOct), pmesh->getY(iOct), 
                  is_ghost ?  pmesh->getXghost(iOct_neigh) : 
                              pmesh->getX     (iOct_neigh),
                  is_ghost ?  pmesh->getYghost(iOct_neigh) : 
                              pmesh->getY     (iOct_neigh)  );
    }

    return res;

  } // get_relative_position

  /// Signed coordinates for arrays with ghosts
  using coord_g_t = Kokkos::Array<int32_t, 3>;

  struct get_pos_t{
    bool in_domain;  //! true if index is inside local domain (coords invalid if false)
    coord_g_t pos_in_local;  //! position in local block ( will be in ghost zone (-1,0,0) is left ghost )
    coord_t pos_in_neighbor;  //! position in neighbor block (cannot be outside neighbor)
  };

  // =======================================================
  // =======================================================
  /**
   * convert coordinates (i,j,k) of a given of a block of sizes (bx,by,bz)
   * into its corresponding linearized index in the same block but with 
   * ghost cells.
   * Copied from utils_block.h to take into account unsigned coordinates
   */
  template <int dim>
  KOKKOS_INLINE_FUNCTION
  static uint32_t coord_to_index_coord_g(coord_g_t   coords, 
                            blockSize_t bSizes,
                            uint32_t    ghostWidth)
  {

    const int32_t i = coords[IX] + ghostWidth;
    const int32_t j = coords[IY] + ghostWidth;
    const int32_t k = coords[IZ] + ghostWidth;

    const uint32_t& bx = bSizes[IX];
    const uint32_t& by = bSizes[IY];
    //const uint32_t& bz = bSizes[IZ];

    uint32_t res = dim == 2 ?
      i + (bx+2*ghostWidth)*j : 
      i + (bx+2*ghostWidth)*j + (bx+2*ghostWidth)*(by+2*ghostWidth)*k;

    return res;

  } // coord_to_index_g

  /**
   * Get the position of index in local and neighbor block when both blocks have the same size
   * 
   * \return see struct get_pos_t 
   **/
  template <int ndim>
  static get_pos_t get_pos( 
          index_t index, 
          blockSize_t blockSizes, 
          int ghostWidth,
          DIR_ID dir, FACE_ID face)
  {
    get_pos_t res;

    const int bx = blockSizes[IX];
    const int by = blockSizes[IY];
    const int bz = (ndim==2) ? 1 : blockSizes[IZ];

    index_t size_borderX = ghostWidth*by*bz;
    index_t size_borderY = bx*ghostWidth*bz;
    index_t ghostWidth_Z = ndim == 3 ? ghostWidth : 0 ; // No ghosts along Z in 2D
    const index_t size_borderZ = bx*by*ghostWidth_Z;

    if((index < size_borderX and dir == DIR_X) or
       (index < size_borderY and dir == DIR_Y) or
       (index < size_borderZ and dir == DIR_Z))
    {
      res.in_domain = true;
      coord_t coord_border; // Coordinate inside border
      if( dir==DIR_X )
        coord_border = index_to_coord(index, ghostWidth, by, bz);
      else if( dir==DIR_Y )
        coord_border = index_to_coord(index, bx, ghostWidth, bz);
      else if( dir==DIR_Z )
        coord_border = index_to_coord(index, bx, by, ghostWidth_Z);

      res.pos_in_local = {(int32_t)coord_border[IX],
                          (int32_t)coord_border[IY], 
                          (int32_t)coord_border[IZ]};
      // shift coord to face center
      if (dir == DIR_X)
        res.pos_in_local[IX] -= ghostWidth;
      if (dir == DIR_Y)
        res.pos_in_local[IY] -= ghostWidth;
      if (dir == DIR_Z)
        res.pos_in_local[IZ] -= ghostWidth_Z; 

      if ( face == FACE_RIGHT )
      {
        // if necessary shift coordinate to the right
        if (dir == DIR_X)
          res.pos_in_local[IX] += (bx+ghostWidth);
        if (dir == DIR_Y)
          res.pos_in_local[IY] += (by+ghostWidth);
        if (dir == DIR_Z)
          res.pos_in_local[IZ] += (bz+ghostWidth_Z);
      }

      res.pos_in_neighbor = {coord_border[IX],
                          coord_border[IY], 
                          coord_border[IZ]};
      // if necessary, shift border coords to access input (neighbor octant) cell data
      if ( face == FACE_LEFT )
      {
        if ( dir == DIR_X )
          res.pos_in_neighbor[IX] += (bx - ghostWidth);
        if ( dir == DIR_Y )
          res.pos_in_neighbor[IY] += (by - ghostWidth);
        if ( dir == DIR_Z )
          res.pos_in_neighbor[IZ] += (bz - ghostWidth_Z);
      }
    }
    else
    {
      res.in_domain = false;
    }

    return res;
  }

  // ==============================================================
  // ==============================================================
  /**
   * Fill ghost cells for octant touching an external border.
   *
   * \note PERIODIC border condition if already taken into account
   * when dealing with neighbor of same size.
   *
   */
  template <int ndim>  
  KOKKOS_INLINE_FUNCTION
  void fill_ghost_face_external_border(uint32_t iOct,
                                          uint32_t iOct_local,
                                          index_t  index_in,
                                          DIR_ID   dir,
                                          FACE_ID  face) const
  {

    get_pos_t gp = get_pos<ndim>( index_in, blockSizes, ghostWidth, dir, face );
    
    if( gp.in_domain )
    {
      const int bx = blockSizes[IX];
      const int by = blockSizes[IY];
      const int bz = (ndim==2) ? 1 : blockSizes[IZ];

      // Compute index to write to in local block with ghosts
      uint32_t index_cur = coord_to_index_coord_g<ndim>( gp.pos_in_local, blockSizes, ghostWidth );

      // normal momentum sign
      real_t sign_u = 1.0;
      real_t sign_v = 1.0;
      real_t sign_w = 1.0;

      coord_g_t coord_in = {gp.pos_in_local[IX],
                            gp.pos_in_local[IY],
                            gp.pos_in_local[IZ]};

      // absorbing border : we just copy/mirror data 
      // from the last inner cells into ghost cells
      if ( (params.boundary_type_xmin == BC_ABSORBING and face == FACE_LEFT) or
           (params.boundary_type_xmax == BC_ABSORBING and face == FACE_RIGHT) or
           (params.boundary_type_ymin == BC_ABSORBING and face == FACE_LEFT) or
           (params.boundary_type_ymax == BC_ABSORBING and face == FACE_RIGHT) or
           (params.boundary_type_zmin == BC_ABSORBING and face == FACE_LEFT) or
           (params.boundary_type_zmax == BC_ABSORBING and face == FACE_RIGHT)  ) 
      {
        if (dir == DIR_X and face == FACE_LEFT)
          coord_in[IX] = 0;
        if (dir == DIR_X and face == FACE_RIGHT)
          coord_in[IX] = bx - 1;
        if (dir == DIR_Y and face == FACE_LEFT)
          coord_in[IY] = 0;
        if (dir == DIR_Y and face == FACE_RIGHT)
          coord_in[IY] = by - 1;        
        if (dir == DIR_Z and face == FACE_LEFT)
          coord_in[IZ] = 0;
        if (dir == DIR_Z and face == FACE_RIGHT)
          coord_in[IZ] = bz - 1;
      } // end ABSORBING


      // reflecting border : we just copy/mirror data 
      // from inner cells into ghost cells, and invert
      // normal momentum
      if ( (params.boundary_type_xmin == BC_REFLECTING and face == FACE_LEFT) or
           (params.boundary_type_xmax == BC_REFLECTING and face == FACE_RIGHT) or
           (params.boundary_type_ymin == BC_REFLECTING and face == FACE_LEFT) or
           (params.boundary_type_ymax == BC_REFLECTING and face == FACE_RIGHT) or
           (params.boundary_type_zmin == BC_REFLECTING and face == FACE_LEFT) or
           (params.boundary_type_zmax == BC_REFLECTING and face == FACE_RIGHT)  ) 
      {

        if (dir == DIR_X and face == FACE_LEFT) {
          coord_in[IX] = ghostWidth - 1 - gp.pos_in_local[IX];
          sign_u = -1.0;
        }
        if (dir == DIR_X and face == FACE_RIGHT) {
          coord_in[IX] = 2 * bx + ghostWidth - 1 - gp.pos_in_local[IX];
          sign_u = -1.0;
        }
        if (dir == DIR_Y and face == FACE_LEFT) {
          coord_in[IY] = ghostWidth - 1 - gp.pos_in_local[IY];
          sign_v = -1.0;
        }
        if (dir == DIR_Y and face == FACE_RIGHT) {
          coord_in[IY] = 2 * by + ghostWidth - 1 - gp.pos_in_local[IY];
          sign_v = -1.0;
        }
        if (dir == DIR_Z and face == FACE_LEFT) {
          coord_in[IZ] = ghostWidth - 1 - gp.pos_in_local[IZ];
          sign_w = -1.0;
        }
        if (dir == DIR_Z and face == FACE_RIGHT) {
          coord_in[IZ] = 2 * bz + ghostWidth - 1 - gp.pos_in_local[IZ];
          sign_w = -1.0;
        }
      } // end REFLECTING

      // index from which data will be copied
      // convert coord_in into an index

      // version 1 : use global array U
      // uint32_t index = (coord_in[IX]-ghostWidth) + bx*(coord_in[IY]-ghostWidth);
      // Ugroup(index_cur, fm[ID], iOct_local) = U(index, fm[ID], iOct);
      // Ugroup(index_cur, fm[IP], iOct_local) = U(index, fm[IP], iOct);
      // Ugroup(index_cur, fm[IU], iOct_local) = U(index, fm[IU], iOct) * sign_u;
      // Ugroup(index_cur, fm[IV], iOct_local) = U(index, fm[IV], iOct) * sign_v;

      // version 2 : use array Ugroup and
      // assume inner cells have already been copied 
      uint32_t index = coord_to_index_coord_g<ndim>( coord_in, blockSizes, ghostWidth );
      Ugroup(index_cur, fm[ID], iOct_local) = Ugroup(index, fm[ID], iOct_local);
      Ugroup(index_cur, fm[IP], iOct_local) = Ugroup(index, fm[IP], iOct_local);
      Ugroup(index_cur, fm[IU], iOct_local) = Ugroup(index, fm[IU], iOct_local) * sign_u;
      Ugroup(index_cur, fm[IV], iOct_local) = Ugroup(index, fm[IV], iOct_local) * sign_v;
      if(ndim == 3)
        Ugroup(index_cur, fm[IW], iOct_local) = Ugroup(index, fm[IW], iOct_local) * sign_w;

      if (copy_gravity) {
          Ugroup(index_cur, fm[IGX], iOct_local) = Ugroup(index, fm[IGX], iOct_local);
          Ugroup(index_cur, fm[IGY], iOct_local) = Ugroup(index, fm[IGY], iOct_local);
      } // end if copy
      
    } // end if admissible values

  } // fill_ghost_face_external_border

  // ==============================================================
  // ==============================================================
  /**
   * Fill (copy) ghost cell data of current octant (iOct) from
   * a neighbor octant in case neighbor has the same size (i.e.
   * same AMR level).
   *
   * \param[in] iOct global index to current octant
   * \param[in] iOct_local local index (i.e. inside group) to current octant
   * \param[in] iOct_neigh global index to neighbor octant
   * \param[in] is_ghost boolean value, true if neighbor is MPI ghost octant
   * \param[in] index integer used to map the ghost cell to fill
   * \param[in] dir identifies direction of the face border to be filled
   * \param[in] face are we dealing with a left or right interface (as seen from current cell)
   * 
   * Remember that a left interface (for current octant) is a right interface for neighbor octant.
   */
  template <int ndim>  
  KOKKOS_INLINE_FUNCTION
  void fill_ghost_face_same_size(uint32_t iOct,
                                    uint32_t iOct_local,
                                    uint32_t iOct_neigh,
                                    bool     is_ghost,
                                    index_t  index,
                                    DIR_ID   dir,
                                    FACE_ID  face) const
  {
    
    get_pos_t gp = get_pos<ndim>( index, blockSizes, ghostWidth, dir, face );
    if( gp.in_domain )
    {
      // Compute index to write to in local block with ghosts
      uint32_t index_cur = coord_to_index_coord_g<ndim>( gp.pos_in_local, blockSizes, ghostWidth );
      // Compute index to fetch from neighbor in block without ghosts
      uint32_t index_border = coord_to_index_g<ndim>( gp.pos_in_neighbor, blockSizes, 0 );

      if (is_ghost)
      {
        Ugroup(index_cur, fm[ID], iOct_local) = U_ghost(index_border, fm[ID], iOct_neigh);
        Ugroup(index_cur, fm[IP], iOct_local) = U_ghost(index_border, fm[IP], iOct_neigh);
        Ugroup(index_cur, fm[IU], iOct_local) = U_ghost(index_border, fm[IU], iOct_neigh);
        Ugroup(index_cur, fm[IV], iOct_local) = U_ghost(index_border, fm[IV], iOct_neigh);

        if (copy_gravity) { 
          Ugroup(index_cur, fm[IGX], iOct_local) = U_ghost(index_border, fm[IGX], iOct_neigh);
          Ugroup(index_cur, fm[IGY], iOct_local) = U_ghost(index_border, fm[IGY], iOct_neigh);
        }

      } 
      else
      {
        
        Ugroup(index_cur, fm[ID], iOct_local) = U(index_border, fm[ID], iOct_neigh);
        Ugroup(index_cur, fm[IP], iOct_local) = U(index_border, fm[IP], iOct_neigh);
        Ugroup(index_cur, fm[IU], iOct_local) = U(index_border, fm[IU], iOct_neigh);
        Ugroup(index_cur, fm[IV], iOct_local) = U(index_border, fm[IV], iOct_neigh);

        if (copy_gravity) {
          Ugroup(index_cur, fm[IGX], iOct_local) = U(index_border, fm[IGX], iOct_neigh);
          Ugroup(index_cur, fm[IGY], iOct_local) = U(index_border, fm[IGY], iOct_neigh);
        }
      }

    } // end if admissible values for index

  } // fill_ghost_face_same_size

  // ==============================================================
  // ==============================================================
  /**
   * Fill (copy) ghost cell data of current octant (iOct) from
   * a neighbor octant in case neighbor is LARGER (i.e.
   * one level less than current octant's level).
   *
   * \param[in] iOct global index of current octant
   * \param[in] iOct_local local index (i.e. inside group) of current octant
   * \param[in] iOct_neigh global index of neighbor octant
   * \param[in] is_ghost boolean value, true if neighbor is MPI ghost octant
   * \param[in] index integer used to map the ghost cell to fill
   * \param[in] dir identifies direction of the face border to be filled
   * \param[in] face are we dealing with a left or right interface (as seen from current cell)
   * \param[in] loc identifies relative location of current octant and its larger neighbor
   * 
   * Remember that a left interface (for current octant) is a right interface for neighbor octant.
   *
   * Difficulty is to deal with these two possibilities:
   * - current  (small) octant on the right
   * - neighbor (large) octant on the left
   *
   * These 2 situations schematically are
   *  ______               ______    __
   * |      |             |      |  X  |
   * |      |   __    or  |      |  X__|
   * |      |  X  |       |      |
   * |______|  X__|       |______|
   *
   * In this function, we want to fill the "X" ghost cells using data from
   * the (larger) neighbor octant.
   *
   * TODO : do something about hanging nodes, and filling corner ghost cells...
   */
  template <int ndim>  
  KOKKOS_INLINE_FUNCTION
  void fill_ghost_face_larger_size(uint32_t iOct,
                                      uint32_t iOct_local,
                                      uint32_t iOct_neigh,
                                      bool     is_ghost,
                                      index_t  index,
                                      DIR_ID   dir,
                                      FACE_ID  face,
                                      NEIGH_LOC loc) const
  {

    get_pos_t gp = get_pos<ndim>( index, blockSizes, ghostWidth, dir, face );
    if( gp.in_domain )
    {     
      // Offset neighbor coordinates according to position relative to neighbor      
      ComponentIndex3D dim1, dim2;
      if( dir == DIR_X )
      {
        dim1 = IY;
        dim2 = IZ;
      }
      else if( dir == DIR_Y )
      {
        dim1 = IX;
        dim2 = IZ;
      }
      else if( dir == DIR_Z )
      {
        dim1 = IX;
        dim2 = IY;
      }

      coord_t coord_neighbor; 
      // Scale neighbor coordinates because neighbor is larger
      coord_neighbor[dim1] = gp.pos_in_neighbor[dim1]/2;
      coord_neighbor[dim2] = gp.pos_in_neighbor[dim2]/2;
      // Scale distance to border for ghost dimension      
      if(face == FACE_LEFT)
        coord_neighbor[dir] = blockSizes[dir]-1 - (blockSizes[dir]-1-gp.pos_in_neighbor[dir])/2 ;
      else
        coord_neighbor[dir] = gp.pos_in_neighbor[dir]/2;        
      // Shift coordinates according to neighbor position
      if( loc & NEIGH_POS_01 ) // test neighbor position in first dimension (bit mask) 
        coord_neighbor[dim1] += blockSizes[dim1]/2;
      if( loc & NEIGH_POS_10 ) // test neighbor position in second dimension 
        coord_neighbor[dim2] += blockSizes[dim2]/2;

      // Compute index to write to in local block with ghosts
      uint32_t index_cur = coord_to_index_coord_g<ndim>( gp.pos_in_local, blockSizes, ghostWidth );
      // Compute index to fetch from neighbor in block without ghosts
      uint32_t index_border = coord_to_index_g<ndim>( coord_neighbor, blockSizes, 0 );

      if (is_ghost)
      {
      
        Ugroup(index_cur, fm[ID], iOct_local) = U_ghost(index_border, fm[ID], iOct_neigh);
        Ugroup(index_cur, fm[IP], iOct_local) = U_ghost(index_border, fm[IP], iOct_neigh);
        Ugroup(index_cur, fm[IU], iOct_local) = U_ghost(index_border, fm[IU], iOct_neigh);
        Ugroup(index_cur, fm[IV], iOct_local) = U_ghost(index_border, fm[IV], iOct_neigh);

        if (copy_gravity) {
          Ugroup(index_cur, fm[IGX], iOct_local) = U_ghost(index_border, fm[IGX], iOct_neigh);
          Ugroup(index_cur, fm[IGY], iOct_local) = U_ghost(index_border, fm[IGY], iOct_neigh);
        }

      } 
      else
      {

        Ugroup(index_cur, fm[ID], iOct_local) = U(index_border, fm[ID], iOct_neigh);
        Ugroup(index_cur, fm[IP], iOct_local) = U(index_border, fm[IP], iOct_neigh);
        Ugroup(index_cur, fm[IU], iOct_local) = U(index_border, fm[IU], iOct_neigh);
        Ugroup(index_cur, fm[IV], iOct_local) = U(index_border, fm[IV], iOct_neigh);

        if (copy_gravity) {
          Ugroup(index_cur, fm[IGX], iOct_local) = U(index_border, fm[IGX], iOct_neigh);
          Ugroup(index_cur, fm[IGY], iOct_local) = U(index_border, fm[IGY], iOct_neigh);
        }

      }

    } // end if admissible values for index

  } // fill_ghost_face_larger_size

  // ==============================================================
  // ==============================================================
  /**
   * Fill (copy) ghost cell data of current octant (iOct) from
   * a neighbor octant in case neighbor is SMALLER (i.e.
   * one level more than current octant's level).
   *
   * \param[in] iOct global index to current octant
   * \param[in] iOct_local local index (i.e. inside group) to current octant
   * \param[in] iOct_neigh array of size 2 of global indexes to neighbor octants
   * \param[in] is_ghost array of size 2 of boolean values, true if neighbor is MPI ghost octant
   * \param[in] index integer used to map the ghost cell to fill
   * \param[in] dir identifies direction of the face border to be filled
   * \param[in] face are we dealing with a left or right interface (as seen from current cell)
   * \param[in] loc array of size 2 which identifies relative location of current octant and its smaller neighbors
   * 
   * Remember that a left interface (for current octant) is a right interface for neighbor octant.
   *
   * Difficulty is to deal with these two possibilities:
   * current  (large) octant on the right
   * neighbor (small) octant on the left
   *
   * These 2 situations schematically are :
   *        _______             __      _______ 
   *       |       |           |  |    X       |
   *  __   |       |      or   |__|    X       |
   * |  |  X       |                   |       |
   * |__|  x_______|                   |_______|
   *
   * NEIGH_POS_0               NEIGH_POS_1
   *
   *
   */
  template <int ndim>  
  KOKKOS_INLINE_FUNCTION
  void fill_ghost_face_smaller_size(uint32_t iOct,
                                       uint32_t iOct_local,
                                       uint32_t iOct_neigh[ndim == 2 ? 2 : 4],
                                       bool     is_ghost[ndim == 2 ? 2 : 4],
                                       index_t  index,
                                       DIR_ID   dir,
                                       FACE_ID  face,
                                       NEIGH_LOC loc[ndim == 2 ? 2 : 4]) const
  {

    get_pos_t gp = get_pos<ndim>( index, blockSizes, ghostWidth, dir, face );
    if( gp.in_domain )
    {
      // hydrodynamics state variables (initialized to zero)
      // used to accumulate values from smaller octant into
      // large octant ghost cells
      HydroState3d q = {};
      real_t gravity[2] = {};
      
      // Get position in neighbor (as if it was same size)
      coord_t c0_neighbor = gp.pos_in_neighbor;           
      ComponentIndex3D dim1, dim2, dim_ghost;
      if( dir == DIR_X )
      {
        dim_ghost = IX;
        dim1 = IY;
        dim2 = IZ;
      }
      else if( dir == DIR_Y )
      {
        dim_ghost = IY;
        dim1 = IX;
        dim2 = IZ;
      }
      else if( dir == DIR_Z )
      {
        dim_ghost = IZ;
        dim1 = IX;
        dim2 = IY;
      } 
      // Scale in both non-ghost dimensions because neighbor is smaller
      c0_neighbor[dim1] = c0_neighbor[dim1] * 2;
      c0_neighbor[dim2] = c0_neighbor[dim2] * 2;
      // Set position in ghost dimension
      if( face == FACE_LEFT )
        // pos_in_local is negative : add (scaled) to right of ghost domain 
        c0_neighbor[dim_ghost] =  (gp.pos_in_local[dim_ghost]*2) + blockSizes[dim_ghost]; 
      else
        // pos_in_local is blocksize + offset outside of domain
        c0_neighbor[dim_ghost] =  (gp.pos_in_local[dim_ghost] - blockSizes[dim_ghost])*2;

      int dim2_size = ndim - 1;
      // loop inside neighbor block(s) (smaller octant) to accumulate values
      for (int8_t i2 = 0; i2 < dim2_size; ++i2)
      {
        for (int8_t i1 = 0; i1 < 2; ++i1)
        {
          for (int8_t i_ghost = 0; i_ghost < 2; ++i_ghost)
          {
            coord_t pos_neighbor;
            pos_neighbor[dim1] = c0_neighbor[dim1] + i1;
            pos_neighbor[dim2] = c0_neighbor[dim2] + i2;
            pos_neighbor[dim_ghost] = c0_neighbor[dim_ghost] + i_ghost;

            // Offset neighbor coordinates according to position relative to neighbor
            // and determine which neighbor to copy from.
            // note : Copy from multiple neighbors could be needed if blocksize is odd
            //   _____    ___ __...
            // N|_|_|_|  |   |
            // 0|_|_|_|  |___|_...
            // 1|_|_|_|->|   |

            // N|_|_|_|->|___|_...
            // 0|_|_|_|  |   |
            // 2|_|_|_|  |___|_...
            NEIGH_LOC n_loc = NEIGH_POS_00;
            if( pos_neighbor[dim1] >= blockSizes[dim1] ) // test neighbor position in first dimension (bit mask)
            {
              pos_neighbor[dim1] -= blockSizes[dim1];
              n_loc = static_cast<NEIGH_LOC>( n_loc | NEIGH_POS_01 );
            }
            if( pos_neighbor[dim2] >= blockSizes[dim2] ) 
            {
              pos_neighbor[dim2] -= blockSizes[dim2];
              n_loc = static_cast<NEIGH_LOC>( n_loc | NEIGH_POS_10 );
            }
            // Find neighbor from position
            int iNeigh = -1;
            int nb_neighbors = dim2_size * 2;
            for(int i=0; i<nb_neighbors; i++)
              if( loc[i] == n_loc )
                iNeigh = i;

            // Get index to accumulate from neighbor
            uint32_t index_border = coord_to_index_g<ndim>( pos_neighbor, blockSizes, 0 );

            if (is_ghost[iNeigh]) 
            {            
              q[ID] += U_ghost(index_border, fm[ID], iOct_neigh[iNeigh]);
              q[IP] += U_ghost(index_border, fm[IP], iOct_neigh[iNeigh]);
              q[IU] += U_ghost(index_border, fm[IU], iOct_neigh[iNeigh]);
              q[IV] += U_ghost(index_border, fm[IV], iOct_neigh[iNeigh]);

              if (copy_gravity) {
                gravity[0] += U_ghost(index_border, fm[IGX], iOct_neigh[iNeigh]);
                gravity[1] += U_ghost(index_border, fm[IGY], iOct_neigh[iNeigh]);
              }
            }
            else
            {

              q[ID] += U(index_border, fm[ID], iOct_neigh[iNeigh]);
              q[IP] += U(index_border, fm[IP], iOct_neigh[iNeigh]);
              q[IU] += U(index_border, fm[IU], iOct_neigh[iNeigh]);
              q[IV] += U(index_border, fm[IV], iOct_neigh[iNeigh]);

              if (copy_gravity) {
                gravity[0] += U(index_border, fm[IGX], iOct_neigh[iNeigh]);
                gravity[1] += U(index_border, fm[IGY], iOct_neigh[iNeigh]);
              }

            }
          }
        }
      }

      // Compute index to write to in local block with ghosts
      uint32_t index_cur = coord_to_index_coord_g<ndim>( gp.pos_in_local, blockSizes, ghostWidth );

      // copy back accumulated results
      Ugroup(index_cur, fm[ID], iOct_local) = q[ID]/4;
      Ugroup(index_cur, fm[IP], iOct_local) = q[IP]/4;
      Ugroup(index_cur, fm[IU], iOct_local) = q[IU]/4;
      Ugroup(index_cur, fm[IV], iOct_local) = q[IV]/4;

      if (copy_gravity) {
        Ugroup(index_cur, fm[IGX], iOct_local) = gravity[0];
        Ugroup(index_cur, fm[IGY], iOct_local) = gravity[1];
      } // end if copy_gravity
    } // end if admissible values for index

  } // fill_ghost_face_smaller_size

  // ==============================================================
  // ==============================================================
  /**
   * this routine is mainly a driver to safely call these three:
   * - fill_ghost_face_same_size
   * - fill_ghost_face_larger_size
   * - fill_ghost_face_smaller_size
   */
  template <int ndim>
  KOKKOS_INLINE_FUNCTION
  void fill_ghost_face(uint32_t iOct, 
                        uint32_t iOct_local, 
                        index_t  index_in, 
                        DIR_ID   dir, 
                        FACE_ID  face) const
  {

    // probe mesh neighbor information
    uint8_t iface = face + 2*dir;
    uint8_t codim = 1;

    // list of neighbors octant id, neighbor through a given face
    std::vector<uint32_t> neigh;
    std::vector<bool> isghost;

    // ask PABLO to find neighbor octant id accross a given face
    // this fill fill vector neigh and isghost
    pmesh->findNeighbours(iOct, iface, codim, neigh, isghost);

    /*
     * first deal with external border
     */
    if (neigh.size() == 0)
    {

      // if (index_in==0)
      //   printf("[neigh is external] iOct_global=%d iOct_local=%2d ---- dir=%d face=%d \n",iOct, iOct_local, dir, face);

      fill_ghost_face_external_border<ndim>(iOct, iOct_local, index_in, dir, face);
    } 
    
    /*
     * there one neighbor accross face , either same size or larger
     */
    else if (neigh.size() == 1)
    {

      // retrieve neighbor octant id
      uint32_t iOct_neigh = neigh[0];

      /* check if neighbor is larger, it means one of the corner of current octant
       * is a hanging node, there are 2^(ndim-1) distinct geometrical possibilities, 
       * here illustrated with
       * neighbor (large) octant on the left and current (small) octant on the right
       * (in 3d, there is also the front/back displacement of the current octant to take into account) 
       *
       *  _______              ______    __
       * |      |             |      |  |  |
       * |      |   __    or  |      |  |__|
       * |      |  |  |       |      |
       * |______|  |__|       |______|  
       */
      uint32_t neigh_level = (isghost[0] ? pmesh->getLevel(pmesh->getGhostOctant(iOct_neigh)) : pmesh->getLevel(iOct_neigh));
      if ( pmesh->getLevel(iOct) > neigh_level) {

        // if (index_in==0)
        //   printf("[neigh is larger] iOct_global=%d iOct_local=%2d iOct_neigh=%2d ---- \n",iOct, iOct_local, iOct_neigh);

        // Setting interface flag to "bigger"
        Interface_flags(iOct_local) |= (1 << (iface + 6));
	
        NEIGH_LOC loc = get_relative_position<ndim>(iOct, iOct_neigh, isghost[0], dir, face, NEIGH_IS_LARGER);

        fill_ghost_face_larger_size<ndim>(iOct, iOct_local, iOct_neigh, isghost[0], index_in, dir, face, loc);

      }
      else
      {
        // if (index_in==0)
        //   printf("[neigh has same size] iOct_global=%d iOct_local=%2d iOct_neigh=%2d \n",iOct, iOct_local, iOct_neigh);

        fill_ghost_face_same_size<ndim>(iOct, iOct_local, iOct_neigh, isghost[0], index_in, dir, face);

      } // end iOct and iOct_neigh have same size

    } // end neigh.size() == 1
 
    /*
     * there are 3 neighbors accross face, smaller than current octant
     * here we average values read from the smaller octants before copying
     * into ghost cells of the larger octant.
     */
    else if (neigh.size() >= 2)
    {

      // Setting interface flag to "smaller"
      Interface_flags(iOct_local) |= (1<<iface);

      // if (index_in==0)
      //   printf("[neigh has smaller size] iOct_global=%d iOct_local=%2d iOct_neigh0=%2d iOct_neigh1=%2d -- dir=%d face=%d\n",
      //          iOct, iOct_local, neigh[0], neigh[1],dir,face);

      // compute relative position of smaller octant versus current one
      // we do that because I don't know if PABLO always returns the neighbor
      // in that order. To be investigated, it is not clearly stated in PABLO
      // doc (doxygen), it probably require a good reading of PABLO source code
      // and reverse engineering to be sure. Maybe ask PABLO authors in a github issue ?
      constexpr int nb_neigh = std::pow(2,ndim-1); //(ndim == 2) ? 2 : 4; //= 2**(ndim-1); 
      NEIGH_LOC loc[nb_neigh];
      uint32_t iOct_neigh[nb_neigh];
      bool isghost_neigh[nb_neigh];
      for(int i=0; i<nb_neigh; i++)
      {
        iOct_neigh[i] = neigh[i];
        isghost_neigh[i] = isghost[i];
        loc[i] = get_relative_position<ndim>(iOct, neigh[i], isghost[i], dir, face, NEIGH_IS_SMALLER);
      }

      fill_ghost_face_smaller_size<ndim>(iOct, iOct_local, iOct_neigh, 
                                      isghost_neigh, index_in, 
                                      dir, face, loc);
      
    }

  } // fill_ghost_face

  // ==============================================================
  // ==============================================================
  template <int ndim>
  KOKKOS_INLINE_FUNCTION
  void functor(team_policy_t::member_type member) const 
  {
    static_assert(ndim == 2 || ndim == 3 , "CopyFaceBlockCellData only supports 2D and 3D");

    // iOct must span the range [iGroup*nbOctsPerGroup ,
    // (iGroup+1)*nbOctsPerGroup [
    uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;

    // octant id inside the Ugroup data array
    uint32_t iOct_g = member.league_rank();

    // total number of octants
    uint32_t nbOcts = pmesh->getNumOctants();

    // compute first octant index after current group
    uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;

    const uint32_t &bx = blockSizes[IX];
    const uint32_t &by = blockSizes[IY];    

    // maximun number of ghost cells to fill (per face)
    // this number will be used to set the number of working threads
    uint32_t bmax = (bx >= by ) ? bx : by ;   
    if( ndim == 3 )
    {
      const uint32_t &bz = blockSizes[IZ];
      bmax = (bmax >= bz ) ? bmax : bz ;
    }
    uint32_t nbCells = bmax*ghostWidth;
    if( ndim == 3 )
      nbCells *= bmax;

    while (iOct < iOctNextGroup and iOct < nbOcts)
    {
      Interface_flags(iOct_g) = INTERFACE_NONE;

      // perform "vectorized" loop inside a given block data
      Kokkos::parallel_for(
        Kokkos::TeamVectorRange(member, nbCells),
        KOKKOS_LAMBDA(const index_t index)
        {
          // compute face X,left (left)
          fill_ghost_face<ndim>(iOct, iOct_g, index, DIR_X, FACE_LEFT);
          
          // compute face X,right (right)
          fill_ghost_face<ndim>(iOct, iOct_g, index, DIR_X, FACE_RIGHT);
          
          // compute face Y,left (bottom)
          fill_ghost_face<ndim>(iOct, iOct_g, index, DIR_Y, FACE_LEFT);
          
          // compute face Y,right (top)
          fill_ghost_face<ndim>(iOct, iOct_g, index, DIR_Y, FACE_RIGHT);

          if(ndim == 3)
          {
            // compute face Z,left (front)
            fill_ghost_face<ndim>(iOct, iOct_g, index, DIR_Z, FACE_LEFT);
            
            // compute face Z,right (back)
            fill_ghost_face<ndim>(iOct, iOct_g, index, DIR_Z, FACE_RIGHT);
          }
          
        }); // end TeamVectorRange
      
      // increase current octant location both in U and Ugroup
      iOct += nbTeams;
      iOct_g += nbTeams;

    } // end while iOct inside current group of octants

  } // functor<ndim>()

  // ==============================================================
  // ==============================================================
  KOKKOS_INLINE_FUNCTION
  void operator()(team_policy_t::member_type member) const 
  {

    if (params.dimType == TWO_D)
      functor<2>(member);

    if (params.dimType == THREE_D)
      functor<3>(member);

  } // operator()

  //! AMR mesh
  std::shared_ptr<AMRmesh> pmesh;

  //! general parameters
  HydroParams params;

  //! field manager
  id2index_t fm;

  //! block sizes without ghosts
  blockSize_t blockSizes;

  //! ghost width
  uint32_t ghostWidth;

  //! block sizes with    ghosts
  uint32_t bx_g;
  uint32_t by_g;
  uint32_t bz_g;

  //! number of octants per group
  uint32_t nbOctsPerGroup;

  //! heavy data - input - global array of block data in octants own by current MPI process
  DataArrayBlock U;

  //! heavy data - input - global array of block data in MPI ghost octant
  DataArrayBlock U_ghost;

  //! heavy data - output - local group array of block data (with ghosts)
  DataArrayBlock Ugroup;  

  //! id of group of octants to be copied
  uint32_t iGroup;

  //! 2:1 flagging mechanism
  FlagArrayBlock Interface_flags;

  // should we copy gravity ?
  bool copy_gravity;

  // number of dimensions for gravity
  int ndim;

}; // CopyFaceBlockCellDataFunctor

} // namespace muscl_block

} // namespace dyablo

#endif // COPY_FACE_BLOCK_CELL_DATA_FUNCTOR_H_
