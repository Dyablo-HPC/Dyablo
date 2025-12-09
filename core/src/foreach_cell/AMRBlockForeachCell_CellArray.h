#pragma once

#include "kokkos_shared.h"
#include "FieldManager.h"
#include "amr/LightOctree.h"

namespace dyablo {
namespace AMRBlockForeachCell_CellArray_impl{

// TODO remove
struct  CellArray_shape;
struct  CellArray_shape_local;
struct  CellArray_shape_ghosted;

/// Invalid index to rreturn as error value, use CellIndex::is_valid() to check for validity
#define CELLINDEX_INVALID CellIndex{{0,true},0,0,0,0,0,0,CellIndex::INVALID}

/**
 * Search mode for neighbors : don't search outside of local block
 * ErrorMode describes the behavior when target cell is outside of current block:
 * - ASSERT : convert_index fails/crashes (assert in debug, UB in release)
 * - INVALID : convert_index returns CELLINDEX_INVALID
 **/
class SearchMode_local
{
public:
  enum ErrorMode {ASSERT, INVALID};

  SearchMode_local() = delete;
  SearchMode_local(const SearchMode_local& ) = delete;

  KOKKOS_INLINE_FUNCTION
  SearchMode_local( ErrorMode error_mode )
  : _error_mode(error_mode)
  {}

  KOKKOS_INLINE_FUNCTION
  ErrorMode error_mode() const
  {
    return _error_mode;
  }

private:
  ErrorMode _error_mode;
};

/**
 * Search mode for neighbors : use LightOctree to find neighbors
 * SmallerNeighborMode describes which cell is returned when neighbor is smaller
 * (big cell is origin, x is returned neighbor)
 * - ORIGIN : return the top-right cell of the corresponding virtual same-size cell
 *     _ _ ___
 *    |x|_|   |
 *    |_|_|___|
 * - CLOSEST : return the smaller cell closest to the initial cell
 *     _ _ ___
 *    |_|x|   |
 *    |_|_|___|
 */
class SearchMode_neighbor
{
public:
  enum SmallerNeighborMode{ CLOSEST, ORIGIN };
  KOKKOS_INLINE_FUNCTION
  SearchMode_neighbor( const LightOctree& lmesh, SmallerNeighborMode mode )
  : lmesh(lmesh), _smaller_neighbor_mode(mode)
  {}
  SearchMode_neighbor( const SearchMode_neighbor& ) = delete;

  KOKKOS_INLINE_FUNCTION
  SmallerNeighborMode smaller_neighbor_mode() const
  {
    return _smaller_neighbor_mode;
  }

  KOKKOS_INLINE_FUNCTION
  const LightOctree& getLightOctree() const
  {
    return lmesh;
  }
private:
  const LightOctree& lmesh;
  SmallerNeighborMode _smaller_neighbor_mode;
};

struct CellIndex
{
  LightOctree::OctantIndex iOct;
  uint32_t i,j,k;
  uint32_t bx,by,bz;
  enum Status {
    LOCAL_TO_BLOCK,
    SAME_SIZE,
    SMALLER,
    BIGGER,
    BOUNDARY,
    INVALID
  } status;

  /**
   * Difference of level between current cell and original cell used in convert_index() or getNeighbor()
   * note : is 0 for indexes that are local to the block
   **/
  KOKKOS_INLINE_FUNCTION
  int level_diff() const
  {
    return (status==BIGGER)-(status==SMALLER);
  }

  /**
   * Search during convert_index() or getNeighbor() resulted in a CellIndex outside 
   * of local block and neighbor search was disabled
   **/
  KOKKOS_INLINE_FUNCTION
  bool is_valid() const
  {
    return (status!=INVALID) && (status!=BOUNDARY);
  }

  /**
   * Returns true when index operation returns a cell outside of domain boundaries.
   **/
  KOKKOS_INLINE_FUNCTION
  bool is_boundary() const
  {
    return status==BOUNDARY;
  }

  /**
   * index operation did not need neighbor search to get this index. 
   * If is_local() == false, this index can only be used to interact with 
   * arrays with ghosts enabled
   **/
  KOKKOS_INLINE_FUNCTION
  bool is_local() const
  {
    return status==LOCAL_TO_BLOCK;
  }

  /**
   * Get local octant index (cannot be ghost)
   **/
  KOKKOS_INLINE_FUNCTION
  uint32_t getOct() const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG(!iOct.isGhost, "iOct must not be ghost");
    return iOct.iOct;
  }

  using offset_t = Kokkos::Array< int16_t, 3 >;

/**
   * Get a position inside the domain and an offset to get to the current boundary cell
   * compute iCell_inside and offset such that *this == iCell_inside.getNeighbor_ghost(offset, ...)
   * this->is_boundary() must be true
   * 
   * @param iCell_inside (out) closest cell inside domain
   * @param offset (out) offset to apply to iCell_inside to get to current cell
   **/
  KOKKOS_INLINE_FUNCTION
  void getBoundaryPosAndOffset(CellIndex& iCell_inside, offset_t& offset) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG(is_boundary(), "iOct must be in boundary");

    int32_t i = (int32_t)this->i - (int32_t)this->bx;
    int32_t j = (int32_t)this->j - (int32_t)this->by;
    int32_t k = (int32_t)this->k - (int32_t)this->bz;

    uint32_t i_inside = FMIN( FMAX( i, (int32_t)0 ), (int32_t)(bx-1) );
    int16_t i_offset = i - i_inside;
    uint32_t j_inside = FMIN( FMAX( j, (int32_t)0 ), (int32_t)(by-1) );
    int16_t j_offset = j - j_inside;
    uint32_t k_inside = FMIN( FMAX( k, (int32_t)0 ), (int32_t)(bz-1) );
    int16_t k_offset = k - k_inside;

    iCell_inside = {
      this->iOct,
      i_inside,j_inside,k_inside,
      this->bx,this->by,this->bz,
      CellIndex::LOCAL_TO_BLOCK 
    };
    offset = {i_offset, j_offset, k_offset};
  }


  /**
   * Compute neighbor cell index
   * 
   * @param offset offset from the original cell
   * @param search_mode configures how to search when neighbor cell is outside of local block
   * - SearchMode_local : does not look for neighbor octs
   * - SearchMode_neighbor : search cell in neighbor octants
   * (Read SearchMode_* doc for more detail on how to configure them)
   * 
   * Offseting outside the block returns a CellIndex pointing to the 
   * corresponding neighbor octant or an invalid index depending search_mode settings.
   * If a neighbor outside of the local block is returned `is_local()==false`
   * and resulting cell might be non-conforming (`level_diff()` might be != 0).
   * When level_diff() >= 0, result points to the only neighbor cell
   * When level_diff() < 0 (neighbor is smaller), the results depends on search_mode.
   * NOTE: If offset >= 2 outside of the block, resulting cell is one of the subcells in same-size equivalent neighbor 
   * accessing octants that are not direcly contiguous to local octant is undefined behavior, so be careful with block size
   **/
  template <bool search_intermediate = false >
  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor_ghost( const offset_t& offset, const CellArray_shape_ghosted& array ) const;


  /**
   * Compute neighbor index with neighbor-octant search.
   * 
   * @param array an array compatible with the current CellIndex (same block size)   * 
   * Offseting outside the block returns an invalid (is_valid()==false) CellIndex.
   **/
  template <bool search_intermediate = false >
  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor_ghost( const offset_t& offset, const CellArray_shape_local& array ) const;

  template <bool search_intermediate = false >
  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor_ghost_at_level( const uint8_t level, const offset_t& offset, const CellArray_shape_ghosted& array ) const;

  /**
   * Get shape of array and compute neighbor for the right type of shape
   **/
  template< bool search_intermediate = false, typename Array_t >
  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor_ghost( const offset_t& offset, const Array_t& array ) const
  {
    return getNeighbor_ghost<search_intermediate>(offset, array.getShape());
  }

    int32_t i = this->i + offset[IX];
    int32_t j = this->j + offset[IY];
    int32_t k = this->k + offset[IZ];

    if( i<0 || i>=(int32_t)bx || j<0 || j>=(int32_t)by || k<0 || k>=(int32_t)bz )
    {
      // Index is outside of block : find neighbor?
      if constexpr (std::is_same_v<SearchMode, SearchMode_local>)
      { 
        // Local only convert, no neighbor search
        if( search_mode.error_mode() == SearchMode_local::ASSERT )
        {
          DYABLO_ASSERT_KOKKOS_DEBUG(i>=0, "i out of block bounds"); DYABLO_ASSERT_KOKKOS_DEBUG(i<(int32_t)bx, "i out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(j>=0, "j out of block bounds"); DYABLO_ASSERT_KOKKOS_DEBUG(j<(int32_t)by, "j out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(k>=0, "k out of block bounds"); DYABLO_ASSERT_KOKKOS_DEBUG(k<(int32_t)bz, "k out of block bounds");
        }
        return CELLINDEX_INVALID;
      }
      else if constexpr (std::is_same_v<SearchMode, SearchMode_neighbor>)
      { 
        // Neighbor search
        const LightOctree& lmesh = search_mode.getLightOctree();

        LightOctree::offset_t oct_offset{
          (int8_t)std::floor( (float)i/(float)bx ),
          (int8_t)std::floor( (float)j/(float)by ),
          (int8_t)std::floor( (float)k/(float)bz )
        };

        const LightOctree::OctantIndex& iOct = this->iOct;
        if( lmesh.isBoundary( iOct, oct_offset ) )
        {
          return CellIndex{iOct,i+bx,j+by,k+bz,bx,by,bz, CellIndex::BOUNDARY};;
        }

        LightOctree::NeighborList oct_neighbors = lmesh.findNeighbors(iOct, oct_offset);
        DYABLO_ASSERT_KOKKOS_DEBUG( oct_neighbors.size() != 0, "Could not find neighbor" ); 

        int level_diff = lmesh.getLevel(iOct) - lmesh.getLevel(oct_neighbors[0]);
        
        // Compute position of cell in neighbor when neighbor is same size;
        uint32_t i_same = i - oct_offset[IX] * bx;
        uint32_t j_same = j - oct_offset[IY] * by;
        uint32_t k_same = k - oct_offset[IZ] * bz;

        if( level_diff == 0 )
        { // Neighbor is same size
          DYABLO_ASSERT_KOKKOS_DEBUG(i_same<bx, "internal error : i out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(j_same<by, "internal error : j out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(k_same<bz, "internal error : k out of block bounds");
          return CellIndex{
            oct_neighbors[0],
            i_same, j_same, k_same,
            bx, by, bz,
            CellIndex::SAME_SIZE
          };
        }
        else if(level_diff == 1)
        { // Neighbor is larger  

          // Compute suboctant where target cell is located in larger neighbor
          LightOctree::pos_t current_center = lmesh.getCenter(iOct);
          auto current_size = lmesh.getSize(iOct);

          int current_logical_x = std::floor( current_center[IX]/current_size[IX] );
          int current_logical_y = std::floor( current_center[IY]/current_size[IY] );
          int current_logical_z = std::floor( current_center[IZ]/current_size[IZ] );

          auto is_odd = [](int x) {
            return (int)(x%2 != 0);
          };

          int suboctant_offset_x = is_odd( current_logical_x + oct_offset[IX] );
          int suboctant_offset_y = is_odd( current_logical_y + oct_offset[IY] );
          int suboctant_offset_z = is_odd( current_logical_z + oct_offset[IZ] );

          // Offset to select suboctant and /2 for position in larger octant 
          uint32_t i_larger = (i_same+suboctant_offset_x*bx)/2;
          uint32_t j_larger = (j_same+suboctant_offset_y*by)/2;
          uint32_t k_larger = (k_same+suboctant_offset_z*bz)/2;

          DYABLO_ASSERT_KOKKOS_DEBUG(i_larger<bx, "internal error : i out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(j_larger<by, "internal error : j out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(k_larger<bz, "internal error : k out of block bounds");

          CellIndex res{
            oct_neighbors[0], 
            i_larger, j_larger, k_larger,
            bx, by, bz,
            CellIndex::BIGGER
          }; 

          return res;    
        }
        else if(level_diff == -1)
        { // Neighbor is smaller : compute CellIndex of "first neighbor" (neighbor cell closest to origin)

          // Compute cell position in neighbor meta-bloc of size {2*bx, 2*by, 2*bz}
          // Pick same-size cell origin for smaller_neighbor_mode() == ORIGIN
          uint32_t i_smaller = i*2 - oct_offset[IX] * bx * 2; 
          uint32_t j_smaller = j*2 - oct_offset[IY] * by * 2;
          uint32_t k_smaller = k*2 - oct_offset[IZ] * bz * 2;

          if( search_mode.smaller_neighbor_mode() == SearchMode_neighbor::CLOSEST )
          {
            // Pick the smallest index {i_smaller, j_smaller, k_smaller} contiguous to current cell
            i_smaller += (int)(i<0);
            j_smaller += (int)(j<0);
            k_smaller += (int)(k<0);
          }

          DYABLO_ASSERT_KOKKOS_DEBUG(i_smaller<2*bx, "internal error : i out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(j_smaller<2*by, "internal error : j out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(k_smaller<2*bz, "internal error : k out of block bounds");

          // Compute position of suboctant containing "first neighbor" among the 8 suboctants
          int suboctant_x = i_smaller >= bx;    
          int suboctant_y = j_smaller >= by;    
          int suboctant_z = k_smaller >= bz;

          // Shift cell index to appropriate suboctant
          i_smaller -= bx * suboctant_x;
          j_smaller -= by * suboctant_y;
          k_smaller -= bz * suboctant_z;

          DYABLO_ASSERT_KOKKOS_DEBUG(i_smaller<bx, "internal error : i out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(j_smaller<by, "internal error : j out of block bounds");
          DYABLO_ASSERT_KOKKOS_DEBUG(k_smaller<bz, "internal error : k out of block bounds");

          // Find suboctant containing first neighbor
          LightOctree::pos_t current_oct_center = lmesh.getCenter(iOct);
          auto current_oct_size = lmesh.getSize(iOct);
          LightOctree::pos_t neighbor_superoct_center{
            current_oct_center[IX] + oct_offset[IX] * current_oct_size[IX], 
            current_oct_center[IY] + oct_offset[IY] * current_oct_size[IY], 
            current_oct_center[IZ] + oct_offset[IZ] * current_oct_size[IZ] 
          };
          int suboctant = -1;
          for( size_t i=0; i<oct_neighbors.size(); i++ )
          {
            LightOctree::pos_t neighbor_suboct_center = lmesh.getCenter(oct_neighbors[i]);
            // Compute position of suboctant in bigger neighbor octant
            int this_suboctant_x = neighbor_suboct_center[IX] > neighbor_superoct_center[IX];
            int this_suboctant_y = neighbor_suboct_center[IY] > neighbor_superoct_center[IY];
            int this_suboctant_z = neighbor_suboct_center[IZ] > neighbor_superoct_center[IZ];

            // Match suboctant with suboctant containing first neighbor cell
            if( suboctant_x == this_suboctant_x && suboctant_y == this_suboctant_y && suboctant_z == this_suboctant_z )
            {
              suboctant = i;
              break;
            }
          }

          DYABLO_ASSERT_KOKKOS_DEBUG( suboctant != -1, "smaller neighbor : corresponding suboctant not found" );

          return CellIndex{
            oct_neighbors[suboctant], 
            (uint32_t)i_smaller, (uint32_t)j_smaller, (uint32_t)k_smaller,
            bx, by, bz,
            CellIndex::SMALLER};
        }
        else
        {
          DYABLO_ASSERT_KOKKOS_DEBUG(false, "Level-diff doesn't respect 2:1 balance");
          return CELLINDEX_INVALID;
        }
      }
      else
      {
        static_assert( !std::is_same_v<SearchMode, SearchMode>, "Unsupported search mode" );
      }
    }
    else 
    {
      // Index is inside block
      // non-local cells keep their non-local status, but not their level difference
      CellIndex::Status cell_status = this->is_local() ?
                                        CellIndex::LOCAL_TO_BLOCK
                                      : CellIndex::SAME_SIZE;
      return CellIndex{this->iOct, (uint32_t)i, (uint32_t)j, (uint32_t)k, (uint32_t)bx, (uint32_t)by, (uint32_t)bz, cell_status};
    }
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex operator+( const offset_t& offset ) const
  {
    return getNeighbor(offset, SearchMode_local(SearchMode_local::INVALID));
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex getChildren(const CellArray_shape_ghosted& array) const;
  KOKKOS_INLINE_FUNCTION
  CellIndex getParent(const CellArray_shape_ghosted& array) const;

  KOKKOS_INLINE_FUNCTION
  bool operator==(const CellIndex &c2) const {
  return (iOct.iOct == c2.iOct.iOct 
       && iOct.isGhost == c2.iOct.isGhost
       && i == c2.i
       && j == c2.j
       && k == c2.k
       && status == c2.status);
  }

  // TODO : remove legacy getNeighbor functions
  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor( const offset_t& offset) const
  {
    return getNeighbor(offset, SearchMode_local(SearchMode_local::ASSERT));
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor_ghost( const offset_t& offset, const CellArray_shape_local& shape ) const;
  
  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor_ghost( const offset_t& offset, const CellArray_shape_ghosted& shape ) const;
  

  template<typename Array_t>
  KOKKOS_INLINE_FUNCTION
  CellIndex getNeighbor_ghost( const offset_t& offset, const Array_t& array ) const
  {
    return getNeighbor_ghost( offset, array.getShape() );
  }

};
struct CellArray_shape
{
  uint32_t bx=0, by=0, bz=0;
  uint32_t nbFields=0;
  uint32_t nbOcts=0, nbGhosts=0, nbIntermediates=0;

  /**
   * Convert cell index used for another array into an index compatible with current shape. 
   * What happens when *in* is outside of current block depends on search_mode
   * - SearchMode_local : does not look for neighbor octs
   * - SearchMode_neighbor : search cell in neighbor octants
   * (Read SearchMode_* doc for more detail on how to configure them)
   **/
  template<typename SearchMode>
  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index(const CellIndex& in, const SearchMode& search_mode) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG( in.is_valid(), "Index needs to be valid for conversion");

    if( in.bx == bx && in.by == by && in.bz == bz )
      return in;

    int32_t gx = ((int32_t)bx-(int32_t)in.bx)/2;
    int32_t gy = ((int32_t)by-(int32_t)in.by)/2;
    int32_t gz = ((int32_t)bz-(int32_t)in.bz)/2;
    int32_t i = in.i + gx;
    int32_t j = in.j + gy;
    int32_t k = in.k + gz;
    int32_t bx = this->bx;
    int32_t by = this->by;
    int32_t bz = this->bz;

  KOKKOS_INLINE_FUNCTION
  Shape_t getShape() const
  {
    return Shape_t(*this);
  }

  KOKKOS_INLINE_FUNCTION
  operator CellArray_shape() const
  {
    return getShape();
  }

  /**
   * Convert cell index used for another array into an 
   * index compatible with current array. 
   * This method is assuming that the resulting index is valid and in the same block.
   * Neighbor search is never performed, and a resulting index outside of block results in undefined behavior
   **/
  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index(const CellIndex& iCell) const
  {
    return this->getShape().convert_index(iCell);
  }

  /**
   * Same as convert_index, but returns an index with is_valid() == false when resulting index is outside current block
   **/
  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_ghost(const CellIndex& iCell) const
  {
    return this->getShape().convert_index_ghost(iCell);
  }

  /**
   * Get value of field for cell iCell
   * @param iCell cell index of value to fetch( must have a block size compatible with array )
   **/
  KOKKOS_INLINE_FUNCTION
  real_t& at( const CellIndex& iCell, VarIndex field ) const;

  /**
   * Get value of n-th field for cell (skips the conversion with FieldManager)
   * @param iCell cell index of value to fetch
   * @param ivar position of requested field in array (after conversion with FieldManager)
   * NOTE : ivar cannot be a VarIndex
   **/
  KOKKOS_INLINE_FUNCTION
  real_t& at_ivar( const CellIndex& iCell, int ivar ) const;
};

class CellArray_global_ghosted : public CellArray_global{
public :
  View_t Ughost;
  LightOctree lmesh;

  CellArray_global_ghosted() = default;
  CellArray_global_ghosted( const CellArray_global_ghosted& ) = default;

  CellArray_global_ghosted( const CellArray_global& a, const View_t& Ughost, const LightOctree& lmesh )
    : CellArray_global(a), Ughost(Ughost), lmesh(lmesh)
  {}

  using Shape_t = CellArray_shape_ghosted;

  KOKKOS_INLINE_FUNCTION
  Shape_t getShape() const
  {
    return Shape_t(*this);
  }

  KOKKOS_INLINE_FUNCTION
  bool is_allocated() const 
  {
    return U.is_allocated();
  }

  void update_lightOctree(  const LightOctree& lmesh ) // TODO remove this once Kokkos arrays are not resized manually anymore.
  {
    this->lmesh = lmesh;
  }


  /**
   * Convert cell index used for another array into an index compatible with current array. 
   * This may of may not perform a neighbor search for indexes outside of 
   * block depending on how the array was created (see get_global_array, get_global_ghosted_array and allocate_patch_tmp)
   * If a neighbor search is performed the created index has the non-local status (is_local()==false)
   * Converted indexes keep their non-local status after conversion, but not their level difference.
   * Neighbor search is never performed on non-local indexes, is_valid()==false when resulting index is outside of block.
   * All subcells of the ghost cell must be of the same size. (i.e. block size >= 2*offset).
   * NOTE : If it is not the case (i.e. cell-based), use convert_index_getNeighbor() instead;
   * NOTE : use getNeighbor({0/1,0/1,0/1}) to iterate over subcells. 
   *        If block size is odd, you may need to use getNeighbor_ghost();
   **/
  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_ghost(const CellIndex& iCell) const
  {
    return this->getShape().convert_index_ghost(iCell);
  }

  /**
   * Same as convert_index_ghost, but returns the subcell closest to the original cell when level_diff < 0
   * This has the same behaviour as calling getNeighbor_ghost() from a cell at the edge of the block 
   * with the offset corresponding to the ghost position
   * NOTE : read carefully the doc for getNeighbor_ghost(). The behavior when level_diff < 0 (smaller neighbor) might not be what is expected.
   *        This exists for compatibility with cell-based AMR, if your block size is wide enough, use convert_index_ghost() instead
   **/
  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_getNeighbor(const CellIndex& iCell) const
  {
    return this->getShape().convert_index_getNeighbor(iCell);
  }


  /**
   * Get value of field for cell iCell
   * @param iCell cell index of value to fetch( must have a block size compatible with array )
   * Note ; iCell can point to a ghost cell
   **/
  KOKKOS_INLINE_FUNCTION
  real_t& at( const CellIndex& iCell, VarIndex field ) const;

  /**
   * Get value of n-th field for cell (skips the conversion with FieldManager)
   * @param iCell cell index of value to fetch
   * @param ivar position of requested field in array (after conversion with FieldManager)
   * NOTE : ivar cannot be a VarIndex
   **/
  KOKKOS_INLINE_FUNCTION
  real_t& at_ivar( const CellIndex& iCell, int ivar ) const;
};

KOKKOS_INLINE_FUNCTION
CellArray_shape_ghosted::CellArray_shape_ghosted( const CellArray_global_ghosted& o )
 : CellArray_shape_local(o),
   lmesh(o.lmesh)
{}


KOKKOS_INLINE_FUNCTION
CellIndex CellArray_shape_local::convert_index(const CellIndex& in) const
{
  DYABLO_ASSERT_KOKKOS_DEBUG( in.is_valid(), "Index needs to be valid for conversion");
  DYABLO_ASSERT_KOKKOS_DEBUG( in.is_local(), "Index needs to be local for conversion");

  if( in.bx == bx && in.by == by && in.bz == bz )
    return in;

  int32_t gx = ((int32_t)bx-(int32_t)in.bx)/2;
  int32_t gy = ((int32_t)by-(int32_t)in.by)/2;
  int32_t gz = ((int32_t)bz-(int32_t)in.bz)/2;
  int32_t i = in.i + gx;
  int32_t j = in.j + gy;
  int32_t k = in.k + gz;

  DYABLO_ASSERT_KOKKOS_DEBUG(i>=0, "i out of block bounds"); DYABLO_ASSERT_KOKKOS_DEBUG(i<(int32_t)bx, "i out of block bounds");
  DYABLO_ASSERT_KOKKOS_DEBUG(j>=0, "j out of block bounds"); DYABLO_ASSERT_KOKKOS_DEBUG(j<(int32_t)by, "j out of block bounds");
  DYABLO_ASSERT_KOKKOS_DEBUG(k>=0, "k out of block bounds"); DYABLO_ASSERT_KOKKOS_DEBUG(k<(int32_t)bz, "k out of block bounds");

  return CellIndex{in.iOct, (uint32_t)i, (uint32_t)j, (uint32_t)k, bx, by, bz, CellIndex::LOCAL_TO_BLOCK};
}

KOKKOS_INLINE_FUNCTION
CellIndex CellArray_shape_local::convert_index_ghost(const CellIndex& in) const
{
  DYABLO_ASSERT_KOKKOS_DEBUG( in.is_valid(), "Index needs to be valid for conversion");
  DYABLO_ASSERT_KOKKOS_DEBUG( in.is_local(), "Index needs to be local for conversion");

  if( in.bx == bx && in.by == by && in.bz == bz )
    return in;

  int32_t gx = ((int32_t)bx-(int32_t)in.bx)/2;
  int32_t gy = ((int32_t)by-(int32_t)in.by)/2;
  int32_t gz = ((int32_t)bz-(int32_t)in.bz)/2;
  uint32_t i = in.i + gx;
  uint32_t j = in.j + gy;
  uint32_t k = in.k + gz;

  if( i>=bx || j>=by || k>=bz )
    return CELLINDEX_INVALID;

  return CellIndex{in.iOct, i, j, k, bx, by, bz, CellIndex::LOCAL_TO_BLOCK};
}

KOKKOS_INLINE_FUNCTION
CellIndex convert_index_ghost_aux(const CellArray_shape_ghosted& array, const CellIndex& in, CellIndex::offset_t& offset)
{
  DYABLO_ASSERT_KOKKOS_DEBUG( in.is_valid(), "Index needs to be valid for conversion");

  int32_t bx = array.bx;
  int32_t by = array.by;
  int32_t bz = array.bz;

  if( (int32_t)in.bx == bx && (int32_t)in.by == by && (int32_t)in.bz == bz )
    return in;
  
  int32_t gx = (bx-(int32_t)in.bx)/2;
  int32_t gy = (by-(int32_t)in.by)/2;
  int32_t gz = (bz-(int32_t)in.bz)/2;
  int32_t i = in.i + gx;
  int32_t j = in.j + gy;
  int32_t k = in.k + gz;

  if( i<0 || i>=bx || j<0 || j>=by || k<0 || k>=bz )
  {   // Index is outside of block : find neighbor
      // Closest position inside block
      uint32_t i_in = (uint32_t)i;
      uint32_t j_in = (uint32_t)j;
      uint32_t k_in = (uint32_t)k;
      // Offset from _in position
      int8_t di = 0;
      int8_t dj = 0;
      int8_t dk = 0;
      if(i<0)    { di=i   ; i_in=0;    }
      if(i>=bx)  { di=i-bx+1; i_in=bx-1; }
      if(j<0)    { dj=j   ; j_in=0;    }
      if(j>=by)  { dj=j-by+1; j_in=by-1; }
      if(k<0)    { dk=k   ; k_in=0;    }
      if(k>=bz)  { dk=k-bz+1; k_in=bz-1; }

      CellIndex iCell_in{in.iOct, i_in, j_in, k_in, (uint32_t)bx, (uint32_t)by, (uint32_t)bz};
      CellIndex::offset_t offset = {di,dj,dk};
      CellIndex iCell_out = iCell_in.getNeighbor( offset, search_mode );
      return iCell_out;
  }
  else
  { // Index is inside block
    // non-local cells keep their non-local status, but not their level difference
    CellIndex::Status cell_status =  in.is_local()?
                                       CellIndex::LOCAL_TO_BLOCK
                                     : CellIndex::SAME_SIZE;
    return CellIndex{in.iOct, (uint32_t)i, (uint32_t)j, (uint32_t)k, (uint32_t)bx, (uint32_t)by, (uint32_t)bz, cell_status};
  }
}

KOKKOS_INLINE_FUNCTION
CellIndex CellArray_shape_ghosted::convert_index_getNeighbor(const CellIndex& in) const
{
  CellIndex::offset_t offset{};
  return convert_index_ghost_aux(*this, in, offset);
}

KOKKOS_INLINE_FUNCTION
CellIndex CellArray_shape_ghosted::convert_index_ghost(const CellIndex& in) const
{
  CellIndex::offset_t offset{};
  CellIndex iCell_n = convert_index_ghost_aux(*this, in, offset);
  int8_t offset_x = -(offset[IX]<0);
  int8_t offset_y = -(offset[IY]<0);
  int8_t offset_z = -(offset[IZ]<0);
  if( iCell_n.level_diff() == -1 && ( offset_x || offset_y || offset_z))
  {
    CellIndex iCell_res = iCell_n.getNeighbor({ offset_x, offset_y, offset_z });
    iCell_res.status = CellIndex::Status::SMALLER;
    return iCell_res;
  }
  else
  {
    return iCell_n;
  }
}
template< typename View_t >
KOKKOS_INLINE_FUNCTION
real_t& CellArray_base<View_t>::at(const CellIndex& iCell, VarIndex field) const
{
  return this->at_ivar(iCell, fm[field]);
}

template< typename View_t >
KOKKOS_INLINE_FUNCTION
real_t& CellArray_base<View_t>::at_ivar(const CellIndex& iCell, int iVar) const
{
  DYABLO_ASSERT_KOKKOS_DEBUG(bx == iCell.bx, "bx mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(by == iCell.by, "by mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(bz == iCell.bz, "bz mismatch icell vs array");

  uint32_t i = iCell.i + iCell.j*iCell.bx + iCell.k*iCell.bx*iCell.by;
  int nbOcts = this->U.extent(2);
  return U(i, iVar, iCell.iOct.iOct%nbOcts);
}

KOKKOS_INLINE_FUNCTION
real_t& CellArray_global_ghosted::at(const CellIndex& iCell, VarIndex field) const
{
  return this->at_ivar(iCell, fm[field]);
}

KOKKOS_INLINE_FUNCTION
real_t& CellArray_global_ghosted::at_ivar(const CellIndex& iCell, int ivar) const
{
  DYABLO_ASSERT_KOKKOS_DEBUG(bx == iCell.bx, "bx mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(by == iCell.by, "by mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(bz == iCell.bz, "bz mismatch icell vs array");

  uint32_t i = iCell.i + iCell.j*iCell.bx + iCell.k*iCell.bx*iCell.by;
  if( iCell.iOct.isGhost )
  {
    DYABLO_ASSERT_KOKKOS_DEBUG( Ughost.is_allocated(), "Ughost array not allocated" );
    return Ughost(i, ivar, iCell.iOct.iOct);
  }
  else
  {
    return U(i, ivar, iCell.iOct.iOct);
  }
}

KOKKOS_INLINE_FUNCTION
CellIndex CellIndex::getChildren(const CellArray_shape_ghosted& array) const
{
  const LightOctree& lmesh = array.lmesh;

  DYABLO_ASSERT_KOKKOS_DEBUG( this->is_valid(), "Index needs to be valid to get children");

  int8_t quadrant_x = (2*i) / bx; // = floor( i / (bx/2.0) )
  int8_t quadrant_y = (2*j) / by;
  int8_t quadrant_z = (2*k) / bz;

  LightOctree::OctantIndex iOct_c = lmesh.findChild(this->iOct, {quadrant_x, quadrant_y, quadrant_z});

  uint32_t i_c = (2*i) - bx*quadrant_x;
  uint32_t j_c = (2*j) - by*quadrant_y;
  uint32_t k_c = (2*k) - bz*quadrant_z;

  return CellIndex{iOct_c, i_c,j_c,k_c, bx,by,bz, CellIndex::SMALLER};
}

KOKKOS_INLINE_FUNCTION
CellIndex CellIndex::getParent(const CellArray_shape_ghosted& array) const
{
  const LightOctree& lmesh = array.lmesh;

  DYABLO_ASSERT_KOKKOS_DEBUG( this->is_valid(), "Index needs to be valid to get parent");

  const auto lc = lmesh.get_logical_coords(this->iOct);

  Kokkos::Array<uint32_t, 3> logical_coords;
  logical_coords[IX] = (lc[IX] >> 1);
  logical_coords[IY] = (lc[IY] >> 1);
  logical_coords[IZ] = (lc[IZ] >> 1);

  const int8_t quadrant_x = lc[IX] % 2;
  const int8_t quadrant_y = lc[IY] % 2;
  const int8_t quadrant_z = lc[IZ] % 2;

  const LightOctree::OctantIndex iOct_p = lmesh.findParent(this->iOct);

  const uint32_t i_p = ( i + bx * quadrant_x ) >> 1;
  const uint32_t j_p = ( j + by * quadrant_y ) >> 1;
  const uint32_t k_p = ( k + bz * quadrant_z ) >> 1;

  return CellIndex{iOct_p, i_p, j_p, k_p, bx,by,bz, CellIndex::BIGGER};
}


KOKKOS_INLINE_FUNCTION
CellIndex CellIndex::getNeighbor( const offset_t& offset ) const
{
  DYABLO_ASSERT_KOKKOS_DEBUG( this->is_valid(), "Index needs to be valid to get neighbor");

  CellIndex res = *this;
  res.i += offset[IX];
  res.j += offset[IY];
  res.k += offset[IZ];
  res.status = res.is_local()                       
                ? CellIndex::LOCAL_TO_BLOCK
                : CellIndex::SAME_SIZE;

  DYABLO_ASSERT_KOKKOS_DEBUG(res.i < bx, "i out of block bounds");
  DYABLO_ASSERT_KOKKOS_DEBUG(res.j < by, "j out of block bounds");
  DYABLO_ASSERT_KOKKOS_DEBUG(res.k < bz, "k out of block bounds");
 
  return res;
}

template <bool search_intermediate >
KOKKOS_INLINE_FUNCTION
CellIndex CellIndex::getNeighbor_ghost( const offset_t& offset, const CellArray_shape_ghosted& array ) const
{
  const LightOctree& lmesh = array.lmesh;

  DYABLO_ASSERT_KOKKOS_DEBUG(this->is_valid(), "Index needs to be valid to get neighbor");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->bx == array.bx, "bx mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->by == array.by, "by mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->bz == array.bz, "bz mismatch icell vs array");
  //DYABLO_ASSERT_KOKKOS_DEBUG(this->is_local() || this->level_diff() == -1, "iOct should be local to get neighbor (except to find siblings when smaller)");
  DYABLO_ASSERT_KOKKOS_DEBUG(int(this->bx) >= abs(offset[IX])*2 - 1, "Block size not compatible with offset");
  DYABLO_ASSERT_KOKKOS_DEBUG(int(this->by) >= abs(offset[IY])*2 - 1, "Block size not compatible with offset");
  DYABLO_ASSERT_KOKKOS_DEBUG(int(this->bz) >= abs(offset[IZ])*2 - 1, "Block size not compatible with offset");  

  int32_t i = this->i + offset[IX];
  int32_t j = this->j + offset[IY];
  int32_t k = this->k + offset[IZ];

  LightOctree::offset_t oct_offset{
    (int8_t)std::floor( (float)i/(float)bx ),
    (int8_t)std::floor( (float)j/(float)by ),
    (int8_t)std::floor( (float)k/(float)bz )
  };

  if( oct_offset[IX] == 0 && oct_offset[IY] == 0 && oct_offset[IZ] == 0 )
  { // Neighbor cell is inside local octant
    CellIndex res = this->getNeighbor( offset );
    DYABLO_ASSERT_KOKKOS_DEBUG(res.is_valid(), "internal error : found invalid neighbor");
    return res;
  }
  else
  { // Neighbor cell is outside local octant : need to find cell in neighbor octant
    const LightOctree::OctantIndex& iOct = this->iOct; 
    if( lmesh.isBoundary( iOct, oct_offset ) )
    {
      return CellIndex{iOct,i+bx,j+by,k+bz,bx,by,bz, CellIndex::BOUNDARY};
    }
    
    LightOctree::NeighborList oct_neighbors;
    if constexpr (search_intermediate) 
    {
      oct_neighbors = lmesh.findNeighbors_intermediate(iOct, oct_offset);
    } 
    else 
    {
      oct_neighbors = lmesh.findNeighbors(iOct, oct_offset);
    }
    DYABLO_ASSERT_KOKKOS_DEBUG( oct_neighbors.size() != 0, "Could not find neighbor" ); 

    int level_diff = lmesh.getLevel(iOct) - lmesh.getLevel(oct_neighbors[0]);
    
    // Compute position of cell in neighbor when neighbor is same size;
    uint32_t i_same = i - oct_offset[IX] * bx;
    uint32_t j_same = j - oct_offset[IY] * by;
    uint32_t k_same = k - oct_offset[IZ] * bz;
    
    if( level_diff == 0 )
    { // Neighbor is same size
      DYABLO_ASSERT_KOKKOS_DEBUG(i_same<bx, "internal error : i out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(j_same<by, "internal error : j out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(k_same<bz, "internal error : k out of block bounds");
      return CellIndex{
        oct_neighbors[0],
        i_same, j_same, k_same,
        bx, by, bz,
        CellIndex::SAME_SIZE
      };
    }
    else if(level_diff == 1)
    { // Neighbor is larger  

      // Compute suboctant where target cell is located in larger neighbor
      LightOctree::pos_t current_center = lmesh.getCenter(iOct);
      auto current_size = lmesh.getSize(iOct);

      int current_logical_x = std::floor( current_center[IX]/current_size[IX] );
      int current_logical_y = std::floor( current_center[IY]/current_size[IY] );
      int current_logical_z = std::floor( current_center[IZ]/current_size[IZ] );

      auto is_odd = [](int x) {
        return (int)(x%2 != 0);
      };

      int suboctant_offset_x = is_odd( current_logical_x + oct_offset[IX] );
      int suboctant_offset_y = is_odd( current_logical_y + oct_offset[IY] );
      int suboctant_offset_z = is_odd( current_logical_z + oct_offset[IZ] );

      // Offset to select suboctant and /2 for position in larger octant 
      uint32_t i_larger = (i_same+suboctant_offset_x*bx)/2;
      uint32_t j_larger = (j_same+suboctant_offset_y*by)/2;
      uint32_t k_larger = (k_same+suboctant_offset_z*bz)/2;

      DYABLO_ASSERT_KOKKOS_DEBUG(i_larger<bx, "internal error : i out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(j_larger<by, "internal error : j out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(k_larger<bz, "internal error : k out of block bounds");

      CellIndex res{
        oct_neighbors[0], 
        i_larger, j_larger, k_larger,
        bx, by, bz,
        CellIndex::BIGGER
      }; 

      return res;    
    }
    else if(level_diff == -1)
    { // Neighbor is smaller : compute CellIndex of "first neighbor" (neighbor cell closest to origin)

      // Compute cell position in neighbor meta-bloc of size {2*bx, 2*by, 2*bz}
      // Pick the smallest index {i_smaller, j_smaller, k_smaller} contiguous to current cell
      uint32_t i_smaller = i*2 + (int)(i<0) - oct_offset[IX] * bx * 2; 
      uint32_t j_smaller = j*2 + (int)(j<0) - oct_offset[IY] * by * 2;
      uint32_t k_smaller = k*2 + (int)(k<0) - oct_offset[IZ] * bz * 2;

      DYABLO_ASSERT_KOKKOS_DEBUG(i_smaller<2*bx, "internal error : i out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(j_smaller<2*by, "internal error : j out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(k_smaller<2*bz, "internal error : k out of block bounds");

      // Compute position of suboctant containing "first neighbor" among the 8 suboctants
      int suboctant_x = i_smaller >= bx;    
      int suboctant_y = j_smaller >= by;    
      int suboctant_z = k_smaller >= bz;

      // Shift cell index to appropriate suboctant
      i_smaller -= bx * suboctant_x;
      j_smaller -= by * suboctant_y;
      k_smaller -= bz * suboctant_z;

      DYABLO_ASSERT_KOKKOS_DEBUG(i_smaller<bx, "internal error : i out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(j_smaller<by, "internal error : j out of block bounds");
      DYABLO_ASSERT_KOKKOS_DEBUG(k_smaller<bz, "internal error : k out of block bounds");

      // Find suboctant containing first neighbor
      LightOctree::pos_t current_oct_center = lmesh.getCenter(iOct);
      auto current_oct_size = lmesh.getSize(iOct);
      LightOctree::pos_t neighbor_superoct_center{
        current_oct_center[IX] + oct_offset[IX] * current_oct_size[IX], 
        current_oct_center[IY] + oct_offset[IY] * current_oct_size[IY], 
        current_oct_center[IZ] + oct_offset[IZ] * current_oct_size[IZ] 
      };
      int suboctant = -1;
      for( size_t i=0; i<oct_neighbors.size(); i++ )
      {
        LightOctree::pos_t neighbor_suboct_center = lmesh.getCenter(oct_neighbors[i]);
        // Compute position of suboctant in bigger neighbor octant
        int this_suboctant_x = neighbor_suboct_center[IX] > neighbor_superoct_center[IX];
        int this_suboctant_y = neighbor_suboct_center[IY] > neighbor_superoct_center[IY];
        int this_suboctant_z = neighbor_suboct_center[IZ] > neighbor_superoct_center[IZ];

        // Match suboctant with suboctant containing first neighbor cell
        if( suboctant_x == this_suboctant_x && suboctant_y == this_suboctant_y && suboctant_z == this_suboctant_z )
        {
          suboctant = i;
          break;
        }
      }

      DYABLO_ASSERT_KOKKOS_DEBUG( suboctant != -1, "smaller neighbor : corresponding suboctant not found" );

      return CellIndex{
        oct_neighbors[suboctant], 
        (uint32_t)i_smaller, (uint32_t)j_smaller, (uint32_t)k_smaller,
        bx, by, bz,
        CellIndex::SMALLER};
    }
    else
    {
      // Index is inside block
      // non-local cells keep their non-local status, but not their level difference
      CellIndex::Status cell_status =  in.is_local()?
                                        CellIndex::LOCAL_TO_BLOCK
                                      : CellIndex::SAME_SIZE;
      return CellIndex{in.iOct, (uint32_t)i, (uint32_t)j, (uint32_t)k, (uint32_t)bx, (uint32_t)by, (uint32_t)bz, cell_status};
    }
  }
};

// TODO : remove legacy getNeighbor methods
struct CellArray_shape_local : public CellArray_shape
{
  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index(const CellIndex& iCell) const
  {
    return CellArray_shape::convert_index( iCell, SearchMode_local(SearchMode_local::ASSERT) );
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_ghost(const CellIndex& iCell) const
  {
    return CellArray_shape::convert_index( iCell, SearchMode_local(SearchMode_local::INVALID) );
  }
};

struct CellArray_shape_ghosted : public CellArray_shape
{
  LightOctree lmesh;

  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index(const CellIndex& iCell) const
  {
    return CellArray_shape::convert_index( iCell, SearchMode_local(SearchMode_local::ASSERT) );
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_ghost(const CellIndex& iCell) const
  {
    return CellArray_shape::convert_index( iCell, SearchMode_neighbor( this->lmesh, SearchMode_neighbor::ORIGIN ) );
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_getNeighbor(const CellIndex& iCell) const
  {
    return CellArray_shape::convert_index( iCell, SearchMode_neighbor( this->lmesh, SearchMode_neighbor::CLOSEST ) );
  }
};

/**
 * Abstraction for an array containing cell values
 * Cells are indexed by abstracted CellIndexes and 
 * values in cells are accessed through the at() accessor.
 * @tparam has_ghosts_ ghost cells are present
 * @tparam has_intermediate_ intermediate cells are present
 **/
template< bool has_ghosts_, bool has_intermediates_ >
class CellArray_base
{
public:
  using Shape_t = std::conditional_t< has_ghosts_, CellArray_shape_ghosted, CellArray_shape_local> ;
  using View_t = Kokkos::View<real_t***, Kokkos::LayoutLeft>;
  static constexpr bool has_ghosts = has_ghosts_;
  static constexpr bool has_intermediates = has_intermediates_;

  View_t U, Ughost, Uintermediate;    
  Shape_t shape;
  id2index_t fm;

protected: 
  KOKKOS_INLINE_FUNCTION
  CellArray_base( const Shape_t& s, const id2index_t& fm)
    : shape(s), fm(fm)
  {}

public:

  KOKKOS_INLINE_FUNCTION
  CellArray_base() = default;
  
  
  /**
   * Construct a CellArray from a shape and allocate views
   * @param label to label the Kokkos views
   * @param shape size of the blocks and number of octants
   * Note: when has_ghosts or has_intermediates are false, number of ghosts or intermediates must be 0
   **/
  template< typename T >
  CellArray_base( const T& label, const Shape_t& s, const id2index_t& fm)
  : shape(s), fm(fm)
  {
    DYABLO_ASSERT_HOST_RELEASE( has_ghosts || shape.nbGhosts==0, "CellArray_base : ghosts disabled but nbGhosts>0"  );
    DYABLO_ASSERT_HOST_RELEASE( has_intermediates || shape.nbIntermediates==0, "CellArray_base : intermediates disabled but nbIntermediates>0"  );
    
    uint32_t nbCellsPerOct = shape.bx*shape.by*shape.bz;
    U = View_t(label, nbCellsPerOct, s.nbFields, s.nbOcts);
    if constexpr( has_ghosts )
    { 
      // TODO : remove lmesh references
      Ughost = View_t(label, nbCellsPerOct, s.nbFields, s.nbGhosts);
    }
    if constexpr( has_intermediates )
      Uintermediate = View_t(label, nbCellsPerOct, s.nbFields, s.nbGhosts);
  }
  
  KOKKOS_INLINE_FUNCTION
  int nbFields() const
  {
    return shape.nbFields;
  }

  // TODO : unify nbfields/nbFields
  KOKKOS_INLINE_FUNCTION
  int nbfields() const
  {
    return shape.nbFields;
  }

  KOKKOS_INLINE_FUNCTION
  Shape_t getShape() const
  {
    return shape;
  }

  KOKKOS_INLINE_FUNCTION
  operator Shape_t() const
  {
    return getShape();
  }

  KOKKOS_INLINE_FUNCTION
  real_t& at_ivar( const CellIndex& iCell, uint32_t ivar ) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG(ivar < shape.nbFields, "at_ivar : out of range");
    DYABLO_ASSERT_KOKKOS_DEBUG(shape.bx == iCell.bx, "bx mismatch icell vs array");
    DYABLO_ASSERT_KOKKOS_DEBUG(shape.by == iCell.by, "by mismatch icell vs array");
    DYABLO_ASSERT_KOKKOS_DEBUG(shape.bz == iCell.bz, "bz mismatch icell vs array");

    uint32_t i = iCell.i + iCell.j*iCell.bx + iCell.k*iCell.bx*iCell.by;
    if( iCell.iOct.isGhost )
    {
      if constexpr ( !has_ghosts )
      {
        DYABLO_ASSERT_KOKKOS_DEBUG( !iCell.iOct.isGhost, "Accessing ghost in non-ghosted array" );
      }
      return Ughost(i, ivar, iCell.iOct.iOct);
    }
    else
    {
      return U(i, ivar, iCell.iOct.iOct%shape.nbOcts);
    }
  }

  KOKKOS_INLINE_FUNCTION
  real_t& at( const CellIndex& iCell, int ivar ) const
  {
    return at_ivar(iCell, fm[ivar]);
  }

  // TODO : remove legacy convert_index functions
  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index(const CellIndex& iCell) const
  {
    return getShape().convert_index(iCell);
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_ghost(const CellIndex& iCell) const
  {
    return getShape().convert_index_ghost(iCell);
  }

  KOKKOS_INLINE_FUNCTION
  CellIndex convert_index_getNeighbor(const CellIndex& iCell) const
  {
    return getShape().convert_index_getNeighbor(iCell);
  }
};

using CellArray_global = CellArray_base<false, false>;
using CellArray_global_ghosted = CellArray_base<true, false>;

// TODO remove legacy getNeighbor methods
KOKKOS_INLINE_FUNCTION
CellIndex CellIndex::getNeighbor_ghost( const offset_t& offset, const CellArray_shape_local& shape ) const
{
  return getNeighbor( offset, SearchMode_local(SearchMode_local::INVALID) );
}

template <bool search_intermediate >
KOKKOS_INLINE_FUNCTION
CellIndex CellIndex::getNeighbor_ghost( const offset_t& offset, const CellArray_shape_ghosted& shape ) const
{
  return getNeighbor( offset, SearchMode_neighbor( shape.lmesh, SearchMode_neighbor::CLOSEST ) );
}

template <bool search_intermediate >
KOKKOS_INLINE_FUNCTION
CellIndex CellIndex::getNeighbor_ghost_at_level( const uint8_t level, const offset_t& offset, const CellArray_shape_ghosted& array ) const
{
  const LightOctree& lmesh = array.lmesh;

  DYABLO_ASSERT_KOKKOS_DEBUG(this->is_valid(), "Index needs to be valid to get neighbor");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->bx == array.bx, "bx mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->by == array.by, "by mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->bz == array.bz, "bz mismatch icell vs array");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->bx == this->by, "Must have bx = by = bz");
  DYABLO_ASSERT_KOKKOS_DEBUG(this->bx == this->bz, "Must have bx = by = bz");
  //DYABLO_ASSERT_KOKKOS_DEBUG(this->is_local() || this->level_diff() == -1, "iOct should be local to get neighbor (except to find siblings when smaller)");
  DYABLO_ASSERT_KOKKOS_DEBUG(int(this->bx) >= abs(offset[IX])*2 - 1, "Block size not compatible with offset");
  DYABLO_ASSERT_KOKKOS_DEBUG(int(this->by) >= abs(offset[IY])*2 - 1, "Block size not compatible with offset");
  DYABLO_ASSERT_KOKKOS_DEBUG(int(this->bz) >= abs(offset[IZ])*2 - 1, "Block size not compatible with offset");  

  const int32_t i = this->i + offset[IX];
  const int32_t j = this->j + offset[IY];
  const int32_t k = this->k + offset[IZ];

  const LightOctree::offset_t oct_offset{
    (int8_t)std::floor( (float)i/(float)bx ),
    (int8_t)std::floor( (float)j/(float)by ),
    (int8_t)std::floor( (float)k/(float)bz )
  };

  if( oct_offset[IX] == 0 && oct_offset[IY] == 0 && oct_offset[IZ] == 0 )
  { // Neighbor cell is inside local octant
    CellIndex res = this->getNeighbor( offset );
    DYABLO_ASSERT_KOKKOS_DEBUG(res.is_valid(), "internal error : found invalid neighbor");
    return res;
  }
  else
  { // Neighbor cell is outside local octant : need to find cell in neighbor octant
    const LightOctree::OctantIndex& iOct = this->iOct; 
    if ( lmesh.isBoundary( iOct, oct_offset ) )
      return CellIndex{iOct,i+bx,j+by,k+bz,bx,by,bz, CellIndex::BOUNDARY};
    
    const LightOctree::OctantIndex oct_neighbor = lmesh.findNeighbors_at_level(level, iOct, oct_offset);

    if (oct_neighbor.iOct == std::numeric_limits<uint32_t>::max())
      return CellIndex{oct_neighbor, 0, 0, 0, 0, 0, 0, CellIndex::BIGGER};
  
    // Compute position of cell in neighbor when neighbor is same size;
    const uint32_t i_same = i - oct_offset[IX] * bx;
    const uint32_t j_same = j - oct_offset[IY] * by;
    const uint32_t k_same = k - oct_offset[IZ] * bz;
    
    DYABLO_ASSERT_KOKKOS_DEBUG(i_same<bx, "internal error : i out of block bounds");
    DYABLO_ASSERT_KOKKOS_DEBUG(j_same<by, "internal error : j out of block bounds");
    DYABLO_ASSERT_KOKKOS_DEBUG(k_same<bz, "internal error : k out of block bounds");
    return CellIndex{
      oct_neighbor,
      i_same, j_same, k_same,
      bx, by, bz,
      CellIndex::SAME_SIZE
    };
  }

  return CELLINDEX_INVALID;
}

} // namespace CellArray_impl

} // namespace dyablo