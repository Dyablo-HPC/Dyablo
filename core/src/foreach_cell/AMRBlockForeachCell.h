#pragma once

#include "utils/config/ConfigMap.h"
#include "AMRBlockForeachCell_CellArray.h"
#include "user_data/FieldAccessor_impl.h"

namespace dyablo {


/**
 * Constant data in AMRBlockForeachCell
 * This must be copiable to device
 **/
struct AMRBlockForeachCell_CData{
  uint32_t ndim; /// Number of dimensions : 2D or 3D
  uint32_t bx,by,bz; /// Dimensions of cell blocks
  real_t xmin, ymin, zmin; /// min corner of physical domain
  real_t xmax, ymax, zmax; /// min corner of physical domain  
  uint32_t nbOctsPerGroup; /// Group size (Effect will vary between implementation, hint for temporary allocation)
};

/**
 * Information related to the position and size of cells
 * This can be captured on device and referenced inside foreach_patch/cell
 **/
class AMRBlockForeachCell_CellMetaData
{
public:
  using CellIndex = AMRBlockForeachCell_CellArray_impl::CellIndex;
  using pos_t = Kokkos::Array<real_t, 3>;

  inline
  AMRBlockForeachCell_CellMetaData(const AMRBlockForeachCell_CData& cdata, AMRmesh& pmesh)
  : cdata( cdata ), lmesh(pmesh.getLightOctree()),
    level_max(pmesh.get_level_max())
  {
    {
      auto oct_size = pmesh.getStorage().getSize(level_max);
      real_t dx_scale = (cdata.xmax-cdata.xmin)/cdata.bx;
      real_t dy_scale = (cdata.ymax-cdata.ymin)/cdata.by;
      real_t dz_scale = (cdata.zmax-cdata.zmin)/cdata.bz;
      this->size_min = {
        oct_size[IX] * dx_scale,
        oct_size[IY] * dy_scale,
        oct_size[IZ] * dz_scale
      };
    }
  }

  KOKKOS_INLINE_FUNCTION
  const LightOctree& getLightOctree() const
  {
    return lmesh;
  }

  /// Get the physical size of the cell
  KOKKOS_INLINE_FUNCTION
  pos_t getCellSize( LightOctree::level_t level ) const
  {
    return pos_t {
      size_min[IX] * (1 << (level_max-level)),
      size_min[IY] * (1 << (level_max-level)),
      size_min[IZ] * (1 << (level_max-level)),
    };
  }

  KOKKOS_INLINE_FUNCTION
  pos_t getCellSize( const CellIndex& iCell ) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell.is_valid(), "iCell should be valid to get size" );
    return getCellSize( lmesh.getLevel(iCell.iOct()) );
  }
  
  /// Get the physical position of the center of the cell
  KOKKOS_INLINE_FUNCTION
  pos_t getCellCenter( const CellIndex& iCell ) const
  {
    DYABLO_ASSERT_KOKKOS_DEBUG( iCell.is_valid(), "iCell should be valid to get center" );

    const AMRBlockForeachCell_CData& cdata = this->cdata;
    int ndim = cdata.ndim;
    const LightOctree& lmesh = this->lmesh;
    LightOctree::pos_t oct_center = lmesh.getCenter(iCell.iOct());
    pos_t cell_size = this->getCellSize(iCell);

    real_t Lx = (cdata.xmax-cdata.xmin);
    real_t Ly = (cdata.ymax-cdata.ymin);
    real_t Lz = (cdata.zmax-cdata.zmin);

    pos_t res{
      cdata.xmin + oct_center[IX] * Lx + ( iCell.i() - iCell.bx()*0.5 + 0.5 ) * cell_size[IX],
      cdata.ymin + oct_center[IY] * Ly + ( iCell.j() - iCell.by()*0.5 + 0.5 ) * cell_size[IY],
      cdata.zmin + oct_center[IZ] * Lz + ( iCell.k() - iCell.bz()*0.5 + 0.5 ) * cell_size[IZ]
    };

    if(ndim == 2) res[IZ] = 0;

    return res;
  }

  /**
   * Get cell index from position.
   * @param pos must be inside global domain.
   * Can return a local or ghost cell, res.is_valid() == false when cell is not in local LightOctree
   */
  KOKKOS_INLINE_FUNCTION
  CellIndex getCellFromPos( const pos_t& pos ) const
  {
    real_t xmin = cdata.xmin;
    real_t xmax = cdata.xmax;
    real_t ymin = cdata.ymin;
    real_t ymax = cdata.ymax;
    real_t zmin = cdata.zmin;
    real_t zmax = cdata.zmax;
    auto bx = cdata.bx; 
    auto by = cdata.by; 
    auto bz = cdata.bz; 

    // TODO refactor : copied from  ForeachParticle::distribute()
    real_t x = pos[IX];
    real_t y = pos[IY];
    real_t z = pos[IZ];
    real_t x01 = (x-xmin)/(xmax-xmin);
    real_t y01 = (y-ymin)/(ymax-ymin);
    real_t z01 = (z-zmin)/(zmax-zmin);
    assert( x01 > 0 && x01 < 1.0 );
    assert( y01 > 0 && y01 < 1.0 );
    assert( z01 >= 0 && z01 < 1.0 );

    LightOctree::OctantIndex iOct = lmesh.getiOctFromPos( {x01,y01,z01} );
    if(LightOctree::neighbor_not_found(iOct))
      return CELLINDEX_INVALID;

    auto oct_size = lmesh.getSize( iOct );
    LightOctree::pos_t oct_corner = lmesh.getCorner( iOct );
    oct_corner[IX] = xmin + oct_corner[IX] * (xmax-xmin);
    oct_corner[IY] = ymin + oct_corner[IY] * (ymax-ymin);
    oct_corner[IZ] = zmin + oct_corner[IZ] * (zmax-zmin);      
    LightOctree::pos_t cell_size; 
    cell_size[IX] = oct_size[IX] * (xmax-xmin)/bx;
    cell_size[IY] = oct_size[IY] * (ymax-ymin)/by;
    cell_size[IZ] = oct_size[IZ] * (zmax-zmin)/bz;

    uint32_t ix = (x-oct_corner[IX])/cell_size[IX];
    uint32_t iy = (y-oct_corner[IY])/cell_size[IY];
    uint32_t iz = (z-oct_corner[IZ])/cell_size[IZ];      

    return CellIndex{
      iOct, 
      ix, iy, iz, 
      bx, by, bz, 
      CellIndex::Status::LOCAL_TO_BLOCK 
    };  
  }
private:
  const AMRBlockForeachCell_CData cdata;
  LightOctree lmesh;
  uint32_t level_max;
  Kokkos::Array<real_t, 3UL> size_min;
};

/**
 * Interface to iterate over AMR cells.
 * 
 * Introduces the Patch abstraction for hierarchical parallelism : 
 * patches are an arbitrary set of cells for which temporary arrays can be allocated
 * 
 * ```
 *    foreach patch
 *    | allocate temporary arrays
 *    | foreach cell in patch
 *    | | process cell
 * ```
 * 
 * Also provides abstract arrays containing cells
 * 
 * @tparam PatchManager_t provides the actual implementation of the Patch abstraction
 * AMRBlockForeachCell_impl class delegates temporary array management and iteration methods to PatchManager_t
 * 
 * NOTE : instances of this class cannot be copied to device (e.g. referenced inside foreach_patch/cell)
 **/
template< typename PatchManager_t >
class AMRBlockForeachCell_impl{
public:
  using CellIndex = AMRBlockForeachCell_CellArray_impl::CellIndex;
  using CellArray_global = AMRBlockForeachCell_CellArray_impl::CellArray_global;
  using CellArray_shape = AMRBlockForeachCell_CellArray_impl::CellArray_shape;
  using CellArray_global_ghosted = AMRBlockForeachCell_CellArray_impl::CellArray_global_ghosted;
  using SearchMode_local = AMRBlockForeachCell_CellArray_impl::SearchMode_local;
  using SearchMode_neighbor = AMRBlockForeachCell_CellArray_impl::SearchMode_neighbor;
  using SearchMode_intermediates = AMRBlockForeachCell_CellArray_impl::SearchMode_intermediates;
  using CellMetaData = AMRBlockForeachCell_CellMetaData;
  friend CellMetaData;

  using Patch = typename PatchManager_t::Patch;
  using CellArray_patch = typename PatchManager_t::CellArray_patch;
  /// Patch temporary accessor returned by Patch::allocate_tmp() for a Ref from reserve_patch_tmp<MAX_FIELD_COUNT>()
  template< int MAX_FIELD_COUNT >
  using CellArray_patch_impl = typename PatchManager_t::template CellArray_patch_impl<MAX_FIELD_COUNT>;

private:
  using CData = AMRBlockForeachCell_CData;
  AMRmesh& pmesh;
  // Struct constant parameters for all patches 
  const CData cdata;
  PatchManager_t patchmanager;

public:
  AMRBlockForeachCell_impl( AMRmesh & pmesh, ConfigMap& configMap )
  :
    pmesh(pmesh),
    cdata{
      pmesh.getDim(),
      configMap.getValue<uint32_t>("amr", "bx", 0),
      configMap.getValue<uint32_t>("amr", "by", 0),
      configMap.getValue<uint32_t>("amr", "bz", 1),
      configMap.getValue<real_t>("mesh", "xmin", 0),
      configMap.getValue<real_t>("mesh", "ymin", 0),
      configMap.getValue<real_t>("mesh", "zmin", 0),
      configMap.getValue<real_t>("mesh", "xmax", 1),
      configMap.getValue<real_t>("mesh", "ymax", 1),
      configMap.getValue<real_t>("mesh", "zmax", 1),
      configMap.getValue<uint32_t>("amr", "nbOctsPerGroup", 1024)
    },
    patchmanager(cdata, pmesh)
  {}

  int getDim() const 
  {
    return cdata.ndim;
  }

  static constexpr bool has_blocks()
  {return true;}

  // Only available when has_blocks() == true
  Kokkos::Array<uint32_t, 3> blockSize() const
  {
    return {cdata.bx, cdata.by, cdata.bz };
  }

  uint64_t getNumCells() const 
  {
    return (uint64_t)get_amr_mesh().getNumOctants() * cdata.bx * cdata.by * cdata.bz;
  }

  uint64_t getNumCells_global() const 
  {
    return get_amr_mesh().getGlobalNumOctants() * cdata.bx * cdata.by * cdata.bz;
  }

  AMRmesh& get_amr_mesh()
  {
    return pmesh;
  }

  const AMRmesh& get_amr_mesh() const
  {
    return pmesh;
  }

  /**
   * Get CellMetaData related to current mesh
   **/
  CellMetaData getCellMetaData() const
  {
    return AMRBlockForeachCell_CellMetaData(this->cdata, pmesh);
  }

  /**
   * Create a new Patch::CellArray from a global array with ghost zone
   * The slice of U corresponding to the current patch will be exposed inside foreach_patch
   * Only CellIndexes inside the block are allowed for Arrays created with this method : 
   * when CellIndex is outside the block (when iter_space is ghosted, or an offset was applied), 
   * CellArray::convert_index returns an index with status == invalid (no neighbor search is performed)
   **/
  // CellArray_global get_global_array(const DataArrayBlock& U, uint32_t gx, uint32_t gy, uint32_t gz, const id2index_t& fm)
  // {
  //   const CData& cdata = this->cdata;
  //   uint32_t bx = cdata.bx+2*gx;
  //   uint32_t by = cdata.by+2*gy;
  //   uint32_t bz = cdata.bz+2*gz;
  //   assert(U.extent(0) == bx*by*bz);
  //   assert(U.extent(2) >= pmesh.getNumOctants());
  //   assert( cdata.ndim != 2 || bz==1 );

  //   return CellArray_global{U, bx, by, bz, (uint32_t)U.extent(2), fm};
  // }

  [[deprecated("Use UserData::new_temporary_fields() and its accessor instead")]]
  CellArray_global_ghosted allocate_ghosted_array( const std::string& name, uint32_t nbFields )
  {
    const CData& cdata = this->cdata;
    uint32_t bx = cdata.bx;
    uint32_t by = cdata.by;
    uint32_t bz = cdata.bz;
    int nbOcts = pmesh.getNumOctants();
    int nbGhosts = pmesh.getNumGhosts();

    DYABLO_ASSERT_HOST_RELEASE( cdata.ndim != 2 || bz==1, "bz should be 1 in 2D" );

    return CellArray_global_ghosted(name, CellArray_global_ghosted::Shape_t{bx, by, bz, (uint32_t)nbFields, (uint32_t)nbOcts, (uint32_t)nbGhosts, (uint32_t)0});
  }
  /**
   * Reserve a new temporary ghosted cell array local to each patch. 
   * Actual array has to be created with Patch::allocate_tmp() inside the foreach_patch loop.
   * (Actual allocation may happen anywhere between calls to reserve_patch_tmp() and allocate_tmp() )
   * Only CellIndexes inside the block (+ ghosts) are allowed for Arrays created with this method : 
   * For CellIndexes outside the block (when iter_space is has more ghosts, or an offset was applied),
   * CellArray::convert_index returns an index with status == invalid (no neighbor search is performed)
   * @tparam MAX_FIELD_COUNT of the accessors returned by Patch::allocate_tmp() (DYNAMIC_FIELD_COUNT for any number of fields)
   **/
  template< int MAX_FIELD_COUNT = DEFAULT_MAX_FIELD_COUNT >
  typename CellArray_patch_impl<MAX_FIELD_COUNT>::Ref reserve_patch_tmp(std::string name, int gx, int gy, int gz, int nvars)
  {
    return patchmanager.template reserve_patch_tmp<MAX_FIELD_COUNT>(name, gx, gy, gz, nvars);
  }

  /**
   * Call the user-defined function f for each patch
   * @param kernel_name name for the Kokkos kernel
   * @param f a const Patch& patch -> void functor that is compatible with Kokkos
   *        This is usually a KOKKOS_LAMBDA that calls patch.foreach_cells(...)
   **/
  template <typename Function>
  void foreach_patch(const std::string& kernel_name, const Function& f)
  {
    patchmanager.foreach_patch(kernel_name, f);
  }


  template<bool _leaves_local, bool _leaves_ghost, bool _intermediates_local, bool _intermediates_ghost>
  class IterationSpace_fullArray_impl
  {
  private:
    CellArray_shape shape;
    KOKKOS_INLINE_FUNCTION
    uint32_t nbOcts() const 
    {return _leaves_local ? shape.nbOcts : 0;}
    KOKKOS_INLINE_FUNCTION
    uint32_t nbGhosts() const 
    {return _leaves_ghost ? shape.nbGhosts : 0;};
    KOKKOS_INLINE_FUNCTION
    uint32_t nbIntermediateOcts() const 
    {return _intermediates_local ? shape.nbIntermediateOcts : 0;};
    KOKKOS_INLINE_FUNCTION
    uint32_t nbIntermediateGhosts() const 
    {return _intermediates_ghost ? shape.nbIntermediateGhosts : 0;};
  public:
    IterationSpace_fullArray_impl(const CellArray_shape& iter_space)
    : shape(iter_space) 
    {}

    KOKKOS_INLINE_FUNCTION
    uint32_t bx() const         { return shape.bx; }
    KOKKOS_INLINE_FUNCTION
    uint32_t by() const         { return shape.by; }
    KOKKOS_INLINE_FUNCTION
    uint32_t bz() const         { return shape.bz; }

    KOKKOS_INLINE_FUNCTION
    uint32_t iOct_count() const { return nbOcts() + nbGhosts() + nbIntermediateOcts() + nbIntermediateGhosts(); }

    KOKKOS_INLINE_FUNCTION
    CellIndex getCellIndex(uint32_t iOct_in, uint32_t iCell, uint32_t i, uint32_t j, uint32_t k) const
    {
      return getCellIndex(iOct_in, iCell, i, j, k, bx(), by(), bz());
    }
    KOKKOS_INLINE_FUNCTION
    CellIndex getCellIndex(uint32_t iOct_in, uint32_t iCell, uint32_t i, uint32_t j, uint32_t k, uint32_t bx, uint32_t by, uint32_t bz) const
    {
      DYABLO_ASSERT_KOKKOS_DEBUG( iCell == i + j*bx + k*bx*by, "getCellIndex : iCell <-> i,j,k mismatch" );

      using OctantIndex = LightOctree::OctantIndex;
      DYABLO_ASSERT_KOKKOS_DEBUG( iOct_in < iOct_count(), "iOct_in out of range" );

      if constexpr (_leaves_local)
      {
        if( iOct_in < nbOcts() )
        {
          return CellIndex{
            OctantIndex{
              .iOct = iOct_in,
              .isGhost=false,
              .isIntermediate=false,
            }, 
            iCell, i, j, k, bx, by, bz};
        }
      }
      if constexpr (_leaves_ghost)
      {
        if( iOct_in >= nbOcts() 
         && iOct_in < nbOcts()+nbGhosts() )
        {
          return CellIndex{
            OctantIndex{
              .iOct = iOct_in - nbOcts(),
              .isGhost=true,
              .isIntermediate=false,
            }, 
            iCell, i, j, k, bx, by, bz};
        }
      }
      if constexpr (_intermediates_local)
      {
        if( iOct_in >= nbOcts()+nbGhosts() 
         && iOct_in < nbOcts()+nbGhosts()+nbIntermediateOcts() )
        {
          return CellIndex{
            OctantIndex{
              .iOct = iOct_in - nbOcts() - nbGhosts(),
              .isGhost=false,
              .isIntermediate=true,
            }, 
            iCell, i, j, k, bx, by, bz};
        }
      }
      if constexpr (_intermediates_ghost)
      {
        if( iOct_in >= nbOcts()+nbGhosts()+nbIntermediateOcts()
         && iOct_in < nbOcts()+nbGhosts()+nbIntermediateOcts()+nbIntermediateGhosts() )
        {
          return CellIndex{
            OctantIndex{
              .iOct = iOct_in - nbOcts() - nbGhosts() - nbIntermediateOcts(),
              .isGhost=true,
              .isIntermediate=true,
            }, 
            iCell, i, j, k, bx, by, bz};
        }
      }

      return CellIndex{};
    }

    KOKKOS_INLINE_FUNCTION
    LightOctree::OctantIndex getOct(uint32_t iOct_in) const
    {
      using OctantIndex = LightOctree::OctantIndex;
      DYABLO_ASSERT_KOKKOS_DEBUG( iOct_in < iOct_count(), "iOct_in out of range" );

      if constexpr (_leaves_local)
      {
        if( iOct_in < nbOcts() )
        {
          return OctantIndex{
              .iOct = iOct_in,
              .isGhost=false,
              .isIntermediate=false,
            };
        }
      }
      if constexpr (_leaves_ghost)
      {
        if( iOct_in >= nbOcts() 
         && iOct_in < nbOcts()+nbGhosts() )
        {
          return OctantIndex{
              .iOct = iOct_in - nbOcts(),
              .isGhost=true,
              .isIntermediate=false,
            };
        }
      }
      if constexpr (_intermediates_local)
      {
        if( iOct_in >= nbOcts()+nbGhosts() 
         && iOct_in < nbOcts()+nbGhosts()+nbIntermediateOcts() )
        {
          return OctantIndex{
              .iOct = iOct_in - nbOcts() - nbGhosts(),
              .isGhost=false,
              .isIntermediate=true,
            };
        }
      }
      if constexpr (_intermediates_ghost)
      {
        if( iOct_in >= nbOcts()+nbGhosts()+nbIntermediateOcts()
         && iOct_in < nbOcts()+nbGhosts()+nbIntermediateOcts()+nbIntermediateGhosts() )
        {
          return OctantIndex{
              .iOct = iOct_in - nbOcts() - nbGhosts() - nbIntermediateOcts(),
              .isGhost=true,
              .isIntermediate=true,
            };
        }
      }

      return OctantIndex{};
    }
  };
  using IterationSpace_fullArray = IterationSpace_fullArray_impl<true, false, false, false>;
  using IterationSpace_fullArray_ghost = IterationSpace_fullArray_impl<false, true, false, false>;

  /**
   * Same as a single foreach_cell inside foreach_patch with no temporaries
   * Patch policy is ignored here
   **/
  template <typename IterationSpace_t, typename Function>
  void foreach_cell(const std::string& kernel_name, const IterationSpace_t& iter_space, const Function& f) const
  {
    uint32_t bx = iter_space.bx();
    uint32_t by = iter_space.by();
    uint32_t bz = iter_space.bz();
    uint32_t nbCellsPerBlock = bx*by*bz;
    uint32_t nbOcts = iter_space.iOct_count();

    Kokkos::parallel_for( kernel_name, 
      (uint64_t)nbCellsPerBlock*nbOcts, 
      KOKKOS_LAMBDA( uint64_t index )
    {
      uint32_t iOct = index/nbCellsPerBlock;
      index = index%nbCellsPerBlock;

      uint32_t k = index/(bx*by);
      uint32_t j = (index - k*bx*by)/bx;
      uint32_t i = index - j*bx - k*bx*by;

      CellIndex iCell = iter_space.getCellIndex(iOct, index, i, j, k);

      f( iCell );
    });
  }

  /**
   * Call the user-defined function f for each cell and perform a reduction with the provided reducer
   * @param kernel_name name for the Kokkos kernel
   * @param iter_space the iCell parameter in f will take every valid position inside iter_space
   * @param f a const CellIndex& patch, Update_t::value_type& update -> void functor that is compatible with Kokkos
   *        This is usually a CELL_LAMBDA that performs and operation on a cell
   * @param reducer is a Kokkos reducer (eg: Kokkos::Sum<double>) this is the last parameter used in Kokkos::parallel_reduce
   *                (it cannot be just a scalar to perform the default sum operation)
   **/
  template <typename IterationSpace_t, typename Function, typename... Reducer_t>
  void reduce_cell(const std::string& kernel_name, const IterationSpace_t& iter_space, const Function& f, const Reducer_t&... reducer) const
  {
    uint32_t bx = iter_space.bx();
    uint32_t by = iter_space.by();
    uint32_t bz = iter_space.bz();
    uint32_t nbCellsPerBlock = bx*by*bz;
    uint32_t nbOcts = iter_space.iOct_count();

    Kokkos::parallel_reduce( kernel_name, 
      Kokkos::RangePolicy<>(0,nbCellsPerBlock*nbOcts),
      KOKKOS_LAMBDA( uint32_t index, typename Reducer_t::value_type&... update )
    {
      uint32_t iOct = index/nbCellsPerBlock;
      index = index%nbCellsPerBlock;

      uint32_t k = index/(bx*by);
      uint32_t j = (index - k*bx*by)/bx;
      uint32_t i = index - j*bx - k*bx*by;

      CellIndex iCell = iter_space.getCellIndex(iOct, index, i, j, k);
      f( iCell, update... );
    }, reducer...);
  }

  /// Use Kokkos::Sum as default reducer for reduce_cell
  template <typename IterationSpace_t, typename Function, typename... Value_t>
  void reduce_cell(const std::string& kernel_name, const IterationSpace_t& iter_space, const Function& f, Value_t&... reducer) const
  {
    reduce_cell(kernel_name, iter_space, f, Kokkos::Sum<Value_t>(reducer)...);
  }

  // TODO : remove legacy functions
  template <typename Function>
  void foreach_cell(const std::string& kernel_name, const CellArray_shape& iter_space, const Function& f) const
  {
    return foreach_cell(kernel_name, IterationSpace_fullArray(iter_space), f);
  }

  template <typename Function>
  void foreach_cell(const std::string& kernel_name, const CellArray_global_ghosted& iter_space, const Function& f) const
  {
    return foreach_cell(kernel_name, IterationSpace_fullArray(iter_space), f);
  }

  template <typename Function>
  void foreach_ghost_cell(const std::string& kernel_name, const CellArray_shape& iter_space, const Function& f) const
  {
    return foreach_cell(kernel_name, IterationSpace_fullArray_ghost(iter_space), f);
  }

  template <typename Function, typename... Reducer_t>
  void reduce_cell(const std::string& kernel_name, const CellArray_shape& iter_space, const Function& f, const Reducer_t&... reducer) const
  {
    reduce_cell(kernel_name, IterationSpace_fullArray(iter_space), f, reducer...);
  }

  template <typename Function, typename... Reducer_t>
  void reduce_cell(const std::string& kernel_name, const CellArray_global_ghosted& iter_space, const Function& f, const Reducer_t&... reducer) const
  {
    reduce_cell(kernel_name, IterationSpace_fullArray(iter_space), f, reducer...);
  }
};


} // namespace dyablo