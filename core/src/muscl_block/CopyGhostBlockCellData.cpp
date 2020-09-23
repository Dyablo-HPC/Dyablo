#include "muscl_block/CopyGhostBlockCellData.h"

namespace dyablo
{
namespace muscl_block
{

CopyGhostBlockCellDataFunctor::CopyGhostBlockCellDataFunctor(
    std::shared_ptr<AMRmesh> pmesh, HydroParams params, id2index_t fm,
    blockSize_t blockSizes, uint32_t ghostWidth, uint32_t nbOctsPerGroup,
    DataArrayBlock U, DataArrayBlock U_ghost, DataArrayBlock Ugroup,
    uint32_t iGroup, FlagArrayBlock Interface_flags) :
  pmesh(pmesh),
  params(params),
  fm(fm),
  blockSizes(blockSizes),
  ghostWidth(ghostWidth),
  nbOctsPerGroup(nbOctsPerGroup),
  U(U),
  U_ghost(U_ghost),
  Ugroup(Ugroup),
  iGroup(iGroup),
  Interface_flags(Interface_flags)
{
  // in 2d, bz and bz_g are not used
  blockSizes[IZ] = (params.dimType == THREE_D) ? blockSizes[IZ] : 1;
  bx_g = blockSizes[IX] + 2 * ghostWidth;
  by_g = blockSizes[IY] + 2 * ghostWidth;
  bz_g = (params.dimType == THREE_D) ? blockSizes[IZ] + 2 * ghostWidth : 1;;

  // Gravity
  copy_gravity = (params.gravity_type & GRAVITY_FIELD);
  ndim         = (params.dimType == THREE_D ? 3 : 2);
}

// static method which does it all: create and execute functor
void CopyGhostBlockCellDataFunctor::apply(
    std::shared_ptr<AMRmesh> pmesh, ConfigMap configMap, HydroParams params,
    id2index_t fm, blockSize_t blockSizes, uint32_t ghostWidth,
    uint32_t nbOctsPerGroup, DataArrayBlock U, DataArrayBlock U_ghost,
    DataArrayBlock Ugroup, uint32_t iGroup, FlagArrayBlock Interface_flags)
{
  CopyGhostBlockCellDataFunctor functor(pmesh,
                                        params,
                                        fm,
                                        blockSizes,
                                        ghostWidth,
                                        nbOctsPerGroup,
                                        U,
                                        U_ghost,
                                        Ugroup,
                                        iGroup,
                                        Interface_flags);

  /*
   * using kokkos team execution policy
   */
  uint32_t nbTeams_ = configMap.getInteger("amr", "nbTeams", 16);
  functor.nbTeams = nbTeams_;
  // create execution policy
  team_policy_t policy(nbTeams_,
                       Kokkos::AUTO() /* team size chosen by kokkos */);

  // launch computation (parallel kernel)
  Kokkos::parallel_for("dyablo::muscl_block::CopyGhostBlockCellDataFunctor",
                       policy,
                       functor);
}

// } // namespace muscl_block
// } // namespace dyablo

namespace{

using Functor = CopyGhostBlockCellDataFunctor;

uint32_t max_n( uint32_t v )
{
    return v;
}

template< typename T0, typename... Ts >
T0 max_n( T0 v0, T0 v1 , Ts... vs )
{
    return v0 > max_n( v1, vs... ) ? v0 : max_n( v1, vs... );
}

/// Signed coordinates for arrays with ghosts
using coord_g_t = Kokkos::Array<int32_t, 3>;

struct get_pos_t{
    bool in_domain;  //! true if index is inside local domain (coords invalid if false)
    coord_g_t pos_in_local;  //! position in local block ( will be in ghost zone (-1,0,0) is left ghost )
    coord_t pos_in_neighbor;  //! position in neighbor block (cannot be outside neighbor)
    coord_g_t neighbor_pos; //! position of neighbor octant relative to local octant
};

template <int ndim>
uint32_t coord_g_to_index(  coord_g_t   coords, 
                            blockSize_t bSizes,
                            uint32_t    ghostWidth)
{
    const int32_t i = coords[IX] + ghostWidth;
    const int32_t j = coords[IY] + ghostWidth;
    const int32_t k = coords[IZ] + ghostWidth;

    const uint32_t bx = bSizes[IX];
    const uint32_t by = bSizes[IY];
    //const uint32_t& bz = bSizes[IZ];

    uint32_t res = ndim == 2 ?
        i + (bx+2*ghostWidth)*j : 
        i + (bx+2*ghostWidth)*j + (bx+2*ghostWidth)*(by+2*ghostWidth)*k;

    return res;
} // coord_g_to_index

template< int ndim, DIR_ID dir >
get_pos_t get_pos( const Functor& f, Functor::index_t index )
{
    get_pos_t res = {};

    // Construct border dimensions and border axis
    ComponentIndex3D dim_ghosts; // Ghost dimension
    ComponentIndex3D dim1, dim2; // Other dimensions (in ordrer X < Y < Z)
    uint32_t b1, b2;
    // using the axies (dim_ghosts, dim1, dim2),
    // border cells are inside [(0,0,0), (ghostWidth,b1,b2)[ 
    if( dir == DIR_X )
    {
        dim_ghosts  = IX;
        dim1        = IY;
        dim2        = IZ;
        b1 = f.blockSizes[dim1];
        b2 = f.blockSizes[dim2];;
    }
    else if( dir == DIR_Y )
    {
        dim1        = IX;
        dim_ghosts  = IY;
        dim2        = IZ;
        // b1 is larger than for DIM_X to take corners into account
        b1 = f.blockSizes[dim1] + 2 * f.ghostWidth;
        b2 = f.blockSizes[dim2];
    }
    else //if( dir == DIR_Z )
    {
        assert( (dir!=DIR_Z) or (ndim!=2) ); // Cannot use DIR_Z when dim == 2
        dim1        = IX;
        dim2        = IY;
        dim_ghosts  = IZ;
        b1 = f.blockSizes[dim1] + 2 * f.ghostWidth;
        b2 = f.blockSizes[dim2] + 2 * f.ghostWidth;
    }
    uint32_t nbcells_face = b1*b2*f.ghostWidth;
    blockSize_t borderSizes; // current border dimensions
    borderSizes[dim_ghosts] = f.ghostWidth;
    borderSizes[dim1] = b1;
    borderSizes[dim2] = b2;
    blockSize_t ghostWidths; // ghostWidth in different dimensions
    ghostWidths[IX] = f.ghostWidth;
    ghostWidths[IY] = f.ghostWidth;
    ghostWidths[IZ] = (ndim == 2) ? 0 : f.ghostWidth;

    // Skip cell if outside current border (too many compute units)
    if( index < nbcells_face*2 )
    {
        res.in_domain = true;

        //Determine if index is in left or right face
        FACE_ID face = FACE_LEFT;
        if( index >= nbcells_face )
        {
            face = FACE_RIGHT;
            index -= nbcells_face;
        }

        coord_t pos_in_border = index_to_coord(index, borderSizes[IX], borderSizes[IY], borderSizes[IZ] );

        // -- Compute position in local grid
        // GLITCHY : unsigned to signed
        // FACE_LEFT borders originates from (-ghostWidth,-ghostWidth,-ghostWidth)
        res.pos_in_local = {
            static_cast<int32_t>(pos_in_border[IX]) - ghostWidths[IX],
            static_cast<int32_t>(pos_in_border[IY]) - ghostWidths[IY],
            static_cast<int32_t>(pos_in_border[IZ]) - ghostWidths[IZ]
        };
        // Shift coordinates in `dim_ghosts` dimensions for FACE_RIGHT
        if( face == FACE_RIGHT )
            res.pos_in_local[dim_ghosts] += ghostWidths[dim_ghosts] + f.blockSizes[dim_ghosts];
        
        // -- Compute position of neighbor octant + position to read from neighbor grid
        res.neighbor_pos = {0,0,0};
        coord_g_t pos_in_neighbor_aux = res.pos_in_local;
        for( ComponentIndex3D current_dim : {IX, IY, IZ} )
        {
            // "Left" border : shift position inside neighbor to the "right"
            if( pos_in_neighbor_aux[current_dim] < 0 )
            {
                res.neighbor_pos[current_dim] = -1;
                pos_in_neighbor_aux[current_dim] += f.blockSizes[current_dim];
            }
            // "Right" border : shift position inside neighbor to the "left"
            else if( pos_in_neighbor_aux[current_dim] >= f.blockSizes[current_dim] )
            {
                res.neighbor_pos[current_dim] = 1;
                pos_in_neighbor_aux[current_dim] -= f.blockSizes[current_dim];
            }
            // pos_in_neighbor_aux should be inside neighbor domain
            assert( pos_in_neighbor_aux[current_dim] >=0 && pos_in_neighbor_aux[current_dim] < f.blockSizes[current_dim] );
        }
        
        // Cast from signed to unsigned : pos_in_neighbor_aux should be inside domain (see assert above)
        res.pos_in_neighbor = {
            static_cast<uint32_t>(pos_in_neighbor_aux[IX]),
            static_cast<uint32_t>(pos_in_neighbor_aux[IY]),
            static_cast<uint32_t>(pos_in_neighbor_aux[IZ])
        };
    } 
    else 
        // Cell outside of current border : skip
        res.in_domain = false;

    return res;
}

using CellData = HydroState3d;
template <int ndim>
CellData get_cell_data( const Functor& f, uint32_t iOct_local, coord_g_t neighbor, coord_t pos_in_neighbor )
{
    

    uint32_t iOct_global = iOct_local + f.iGroup * f.nbOctsPerGroup;
    
    // Determine codimension
    int count_dims;
    count_dims += std::abs(neighbor[IX]);
    count_dims += std::abs(neighbor[IY]);
    count_dims += std::abs(neighbor[IZ]);
    constexpr uint8_t CODIM_FACE = 1;
    constexpr uint8_t CODIM_CORNER = 2;
    uint8_t pablo_codim = (count_dims == 1) ? CODIM_FACE : CODIM_CORNER;

    solver->amr_mesh->findNeighbours(iOct_global, face, 1, iOct_neighbors, isghost_neighbors);

    return CellData();
}

template <int ndim>
void write_cell_data( const Functor& f, uint32_t iOct_g, coord_g_t pos_in_local, const CellData& data )
{
    uint32_t index_cur = coord_g_to_index<ndim>( pos_in_local, f.blockSizes, f.ghostWidth );
    f.Ugroup(index_cur, f.fm[ID], iOct_g) = data[ID];
    f.Ugroup(index_cur, f.fm[IP], iOct_g) = data[IP];
    f.Ugroup(index_cur, f.fm[IU], iOct_g) = data[IU];
    f.Ugroup(index_cur, f.fm[IV], iOct_g) = data[IV];
    if(ndim == 3)
    {
        f.Ugroup(index_cur, f.fm[IW], iOct_g) = data[IW];
    }
    if(f.copy_gravity)
    {
        f.Ugroup(index_cur, f.fm[IGX], iOct_g) = data[IGX];
        f.Ugroup(index_cur, f.fm[IGY], iOct_g) = data[IGY];
    }
}

template< int ndim, DIR_ID dir >
void fill_ghost_faces( const Functor& f, uint32_t iOct_g, Functor::index_t index )
{
    // Compute positions as if neighbor was same size
    get_pos_t p = get_pos<ndim, dir>(f, index);

    if( p.in_domain )
    {
        // Get data from neighbor position + position inside neighbor
        CellData data = get_cell_data<ndim>( f, iOct_g, p.neighbor_pos, p.pos_in_neighbor );

        // Write data to local cell
        write_cell_data<ndim>( f, iOct_g, p.pos_in_local, data );
    }
}

template< int ndim >
void fill_ghosts(const Functor& f, Functor::team_policy_t::member_type member)
{
    static_assert(ndim == 2 || ndim == 3 , "CopyFaceBlockCellData only supports 2D and 3D");

    const uint32_t iGroup = f.iGroup;
    const uint32_t nbOctsPerGroup = f.nbOctsPerGroup;
    const uint32_t bx = f.blockSizes[IX];
    const uint32_t by = f.blockSizes[IY];
    const uint32_t bz = ndim == 2 ? 1 : f.blockSizes[IZ];
    const uint32_t ghostWidth = f.ghostWidth;
    const uint32_t nbTeams = f.nbTeams;

    // iOct must span the range [iGroup*nbOctsPerGroup , (iGroup+1)*nbOctsPerGroup [
    uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;
    // octant id inside the Ugroup data array
    uint32_t iOct_g = member.league_rank();
    // total number of octants
    uint32_t nbOcts = f.pmesh->getNumOctants();
    // compute first octant index after current group
    uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup;   

    uint32_t nbcells_face_X = ghostWidth*by*bz;
    uint32_t nbcells_face_Y = bx*ghostWidth*bz;
    uint32_t nbcells_face_Z = ghostWidth*by*bz;
    uint32_t nbCells = 2*max_n(nbcells_face_X, nbcells_face_Y, nbcells_face_Z);

    while (iOct < iOctNextGroup and iOct < nbOcts)
    {
      f.Interface_flags(iOct_g) = INTERFACE_NONE;

      // perform "vectorized" loop inside a given block data
      Kokkos::parallel_for(
        Kokkos::TeamVectorRange(member, nbCells),
        KOKKOS_LAMBDA(const Functor::index_t index)
        {
          // compute face X,left (left)
          fill_ghost_faces<ndim, DIR_X>(f, iOct_g, index);
          fill_ghost_faces<ndim, DIR_Y>(f, iOct_g, index);
          if(ndim == 3)
            fill_ghost_faces<ndim, DIR_Z>(f, iOct_g, index);          
        }); // end TeamVectorRange
      
      // increase current octant location both in U and Ugroup
      iOct += nbTeams;
      iOct_g += nbTeams;

    } // end while iOct inside current group of octants

  } // functor<ndim>()

} //namespace

// namespace dyablo
// {
// namespace muscl_block
// {

void CopyGhostBlockCellDataFunctor::operator()(team_policy_t::member_type member) const
{
    if (params.dimType == TWO_D)
      fill_ghosts<2>(*this, member);

    if (params.dimType == THREE_D)
      fill_ghosts<3>(*this, member);
}

} // namespace muscl_block
} // namespace dyablo