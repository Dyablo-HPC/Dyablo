#pragma once

#include "AMRBlockForeachCell.h"
#include "user_data/FieldAccessor_impl.h"

#define PATCH_LAMBDA [&]
#define CELL_LAMBDA KOKKOS_LAMBDA

namespace dyablo {


namespace AMRBlockForeachCell_group_impl{

using namespace AMRBlockForeachCell_CellArray_impl;
using CData = AMRBlockForeachCell_CData;

class PatchManager;

template< int MAX_FIELD_COUNT >
class CellArray_patch_Ref_impl;

/**
 * FieldAccessor to the temporary array of the current patch
 * Get it with Patch::allocate_tmp() from the Ref returned by reserve_patch_tmp()
 * @tparam MAX_FIELD_COUNT as in UserData::FieldAccessor_impl (DYNAMIC_FIELD_COUNT for any number of fields)
 **/
template< int MAX_FIELD_COUNT >
class CellArray_patch_impl : public UserData_Impl::UserData_FieldAccessor_impl<false, MAX_FIELD_COUNT>
{
  friend CellArray_patch_Ref_impl<MAX_FIELD_COUNT>;
  using Base = UserData_Impl::UserData_FieldAccessor_impl<false, MAX_FIELD_COUNT>;
public:
  using Ref = CellArray_patch_Ref_impl<MAX_FIELD_COUNT>;

  CellArray_patch_impl() = default;

private:
  /// Accessor to `storage` (nbOctsPerGroup octants) for the group starting at octant iOct_begin
  CellArray_patch_impl( const CellArray_global& storage, uint32_t iOct_begin )
  {
    this->shape = storage.getShape();
    this->layout_leaves = {
      .octStride = this->shape.bx*this->shape.by*this->shape.bz*this->shape.nbFields,
      .nbOcts = this->shape.nbOcts,
      .nbGhosts = 0,
      .iOct_begin = iOct_begin,
    };
    this->fm_leaves = typename Base::FieldManager( storage._U );
  }
};

using CellArray_patch = CellArray_patch_impl<DEFAULT_MAX_FIELD_COUNT>;

/**
 * Temporary array reserved with reserve_patch_tmp(), owns the storage shared by all patches
 **/
template< int MAX_FIELD_COUNT >
class CellArray_patch_Ref_impl
{
public:
  CellArray_patch_Ref_impl() = default;
  CellArray_patch_Ref_impl( const CellArray_global& storage )
  : storage(storage),
    accessor_0(storage, 0)
  {}

  /// Accessor for the group starting at octant iOct_begin
  CellArray_patch_impl<MAX_FIELD_COUNT> get_accessor( uint32_t iOct_begin ) const
  {
    // Copy the prebuilt accessor (building a dynamic accessor allocates and fills a device View)
    CellArray_patch_impl<MAX_FIELD_COUNT> res = accessor_0;
    res.layout_leaves.iOct_begin = iOct_begin;
    return res;
  }

private:
  CellArray_global storage; /// Owns the memory for all the accessors
  CellArray_patch_impl<MAX_FIELD_COUNT> accessor_0; /// Prebuilt accessor for the group starting at octant 0
};

/**
 * Represents a group of cells to be iterated upon
 * This is an abstract interface for hyerarchical parallelism on cell arrays 
 * It enables the allocation of temporary arrays to store intermediate results 
 * for the current patch
 **/
class Patch{
  friend PatchManager;
public:
  struct PData{
    const CData cdata;
    uint32_t group_begin, nbOctsInGroup;
    //Kokkos::TeamPolicy<Kokkos::IndexType<uint32_t>>::member_type member;
  };

private: 
  PData pdata;

public:
  KOKKOS_INLINE_FUNCTION
  Patch( const PData& pdata )
    : pdata(pdata)
  {}

  /**
   * Apply the user-defined function f to every cell of the patch
   * @param iter_space : the iCell parameter in f will take every valid position inside iter_space
   * @param f : a const CellIndex& iCell -> void function 
   *            This is usually a lambda that class CellArray_patch;reads and modify CellArrays at position iCell
   **/
  template <typename Function>
  void foreach_cell(const CellArray_shape& iter_space, const Function& f) const
  {
    uint32_t bx = iter_space.bx;
    uint32_t by = iter_space.by;
    uint32_t bz = iter_space.bz;

    uint32_t nbOctsInGroup = this->pdata.nbOctsInGroup;
    uint32_t group_begin = this->pdata.group_begin;

    uint32_t nbCellsPerBlock = bx*by*bz;
    Kokkos::parallel_for( "AMRBlockForeachCell::Patch::foreach_cell",
        nbOctsInGroup*nbCellsPerBlock, 
        KOKKOS_LAMBDA (uint32_t index)
    {
      uint32_t iOct = group_begin + index/nbCellsPerBlock;
      index = index%nbCellsPerBlock;

      uint32_t k = (index/bx)/by;
      uint32_t j = (index/bx)%by;
      uint32_t i = index%bx;

      CellIndex iCell = {{iOct,false}, index, i, j, k, bx, by, bz};
      f( iCell );
    });

    //_pdata.member.team_barrier();
  }

  /**
   * Accessor to the temporary array reserved as `array_ref`, for the octants of this patch
   * @tparam MAX_FIELD_COUNT as in UserData::FieldAccessor_impl (DYNAMIC_FIELD_COUNT for any number of fields)
   **/
  template< int MAX_FIELD_COUNT >
  CellArray_patch_impl<MAX_FIELD_COUNT> allocate_tmp( const CellArray_patch_Ref_impl<MAX_FIELD_COUNT>& array_ref ) const
  {
    return array_ref.get_accessor( pdata.group_begin );
  }
};

class PatchManager{
public:
  using Patch = AMRBlockForeachCell_group_impl::Patch;
  using CellArray_patch = AMRBlockForeachCell_group_impl::CellArray_patch;
  template< int MAX_FIELD_COUNT >
  using CellArray_patch_impl = AMRBlockForeachCell_group_impl::CellArray_patch_impl<MAX_FIELD_COUNT>;

private:
  const CData cdata;
  const AMRmesh& pmesh;

public:
  PatchManager(const CData& cdata, const AMRmesh& pmesh)
  : cdata(cdata), pmesh(pmesh)
  {}

  template<int MAX_FIELD_COUNT = DEFAULT_MAX_FIELD_COUNT>
  CellArray_patch_impl<MAX_FIELD_COUNT>::Ref reserve_patch_tmp(std::string name, int gx, int gy, int gz, int nvars)
  {
    const CData& cdata = this->cdata;
    uint32_t bx = cdata.bx+2*gx;
    uint32_t by = cdata.by+2*gy;
    uint32_t bz = cdata.bz+2*gz;
    uint32_t nbOctsPerGroup = cdata.nbOctsPerGroup;
    DYABLO_ASSERT_HOST_RELEASE( cdata.ndim != 2 || bz==1, "bz should be 1 in 2D" );

    // Do not initialize View to improve first-touch behavior
    return { CellArray_global(Kokkos::ViewAllocateWithoutInitializing(name), CellArray_patch::Shape_t{ bx, by, bz, (uint32_t)nvars, nbOctsPerGroup }) };
  }  
  
  template <typename Function>
  void foreach_patch(const std::string& kernel_name, const Function& f) const
  {
    const CData& cdata = this->cdata;

    uint32_t nbOcts = pmesh.getNumOctants();
    uint32_t nbOctsPerGroup = cdata.nbOctsPerGroup;
    for(uint32_t iGroup = 0; iGroup <= nbOcts/nbOctsPerGroup; iGroup++ )
    {
      uint32_t group_begin = nbOctsPerGroup*iGroup;
      uint32_t nbOctsInGroup = std::min( nbOctsPerGroup, nbOcts-group_begin );

      f( Patch({cdata, group_begin, nbOctsInGroup}) );
    }
  }

  // template <typename Function, typename View_t, typename Reducer_t>
  // void reduce_cell(const std::string& kernel_name, const CellArray_base<View_t>& iter_space, const Function& f, const Reducer_t& reducer) const
  // {
  //   this->foreach_patch(kernel_name, [&](const Patch& patch)
  //   {
  //     uint32_t bx = iter_space.bx;
  //     uint32_t by = iter_space.by;
  //     uint32_t bz = iter_space.bz;
  //     uint32_t nbCellsPerBlock = bx*by*bz;

  //     uint32_t nbOctsInGroup = patch.pdata.nbOctsInGroup;
  //     uint32_t group_begin = patch.pdata.group_begin;

  //     typename Reducer_t::value_type val;
  //     Reducer_t reducer_local(val);

  //     Kokkos::parallel_reduce( kernel_name,
  //         Kokkos::RangePolicy<>(0,nbOctsInGroup*nbCellsPerBlock), 
  //         KOKKOS_LAMBDA (uint32_t index, typename Reducer_t::value_type& update)
  //     {
  //       uint32_t iOct = group_begin + index/nbCellsPerBlock;
  //       index = index%nbCellsPerBlock;

  //       uint32_t k = index/(bx*by);
  //       uint32_t j = (index - k*bx*by)/bx;
  //       uint32_t i = index - j*bx - k*bx*by;

  //       CellIndex iCell = {{iOct,false}, i, j, k, bx, by, bz};
  //       f( iCell, update );
  //     }, reducer_local );
  //     reducer.join( reducer.reference(), val);
  //   });
  // }
};

} // namespace AMRBlockForeachCell_group_impl

using AMRBlockForeachCell_group = AMRBlockForeachCell_impl<AMRBlockForeachCell_group_impl::PatchManager>;


} // namespace dyablo