#pragma once

#include "shared/kokkos_shared.h"
#include "shared/FieldManager.h"
#include "shared/HydroState.h"

#include "shared/LightOctree.h"

// utils block
#include "muscl_block/utils_block.h"

namespace dyablo {
namespace muscl_block {

class AMRBlockForeachCell_Base
{
public:
  struct CellIndex{
    uint32_t iOct, i, j, k; 
    uint32_t bx, by, bz;

    using offset_t = Kokkos::Array<int8_t,3>;

    KOKKOS_INLINE_FUNCTION
    static CellIndex invalid(){
      return CellIndex{0,0,(uint32_t)-1};
    }

    KOKKOS_INLINE_FUNCTION
    bool is_valid()
    {
      return j != invalid().j;
    }

    KOKKOS_INLINE_FUNCTION
    CellIndex getNeighbor( const offset_t& offset )
    {
      CellIndex res = *this;
      res.i += offset[IX];
      res.j += offset[IY];
      res.k += offset[IZ];

      if(res.i >= bx || res.j >= by || res.k >= bz )
        return invalid();
      else
        return res;
    }
    KOKKOS_INLINE_FUNCTION
    CellIndex operator+( const offset_t& offset )
    {
      CellIndex res = *this;
      res.i += offset[IX];
      res.j += offset[IY];
      res.k += offset[IZ];

      assert(res.i < bx || res.j < by || res.k < bz );
      
      return res;      
    }
  };

  template< typename View_t >
  class CellArray_impl{
    public:
      KOKKOS_INLINE_FUNCTION
      CellArray_impl(){}

      KOKKOS_INLINE_FUNCTION
      CellArray_impl( const View_t& U, uint32_t bx, uint32_t by, uint32_t bz, const id2index_t& fm)
      : U(U), bx(bx), by(by), bz(bz), fm(fm)
      {
        assert( bx*by*bz == U.extent(0) ); //Block sizes don't match 
      }

      CellArray_impl(const CellArray_impl& ) = default;
      CellArray_impl& operator=(const CellArray_impl& ) = default;
      CellArray_impl(CellArray_impl&& ) = default;

      KOKKOS_INLINE_FUNCTION
      real_t& getField(const CellIndex& iCell, VarIndex field) const
      {
        assert( iCell.bx == bx ); // iCell is not compatible with this array
        assert( iCell.by == by );
        assert( iCell.bz == bz );
        uint32_t i = iCell.i + iCell.j*iCell.bx + iCell.k*iCell.bx*iCell.by;
        return U(i, fm[field], iCell.iOct);
      }

      KOKKOS_INLINE_FUNCTION
      real_t& operator()(const CellIndex& iCell, VarIndex field) const
      {
        return getField(iCell, field);
      }

      KOKKOS_INLINE_FUNCTION
      HydroState3d at(const CellIndex& iCell) const
      {
        HydroState3d res;
        for(VarIndex v : {ID,IP,IU,IV,IW})
          res[v] = getField(iCell,v);
        return res;
      }

      KOKKOS_INLINE_FUNCTION
      void set(const CellIndex& iCell, const HydroState3d& val) const
      {
        for(VarIndex v : {ID,IP,IU,IV,IW})
          getField(iCell,v) = val[v];
      }

      /***
       * Get the index of cell at position i',j',k' in current Array 
       * corresponding to cell at position i,j,k in array referenced by in
       * 
       * ex : assuming `this` has one more ghost compared to the array pointed by in
       * in : has blocks 4x4
       * this : has blocks 6x6
       * 
       * iCell in `in` :        iCell in result: 
       * 1*bx+0 = 4             2*bx_g+1 = 13
       *                         _ _ _ _ _ _
       *    _ _ _ _             |g|g|g|g|g|g|
       *   |_|_|_|_|            |g|_|_|_|_|g|
       *   |x|_|_|_|            |g|x|_|_|_|g|
       *   |...                 |...
       ***/
      KOKKOS_INLINE_FUNCTION   
      CellIndex convert_index(const CellIndex& in) const
      {
        int32_t gx = ((int32_t)bx-(int32_t)in.bx)/2;
        int32_t gy = ((int32_t)by-(int32_t)in.by)/2;
        int32_t gz = ((int32_t)bz-(int32_t)in.bz)/2;
        uint32_t i = in.i + gx;
        uint32_t j = in.j + gy;
        uint32_t k = in.k + gz;

        if( i>=bx || j>=by || k>=bz )
        {
          return CellIndex::invalid();
        }
        else
        {
          uint32_t iOct = in.iOct%U.extent(2);
          return CellIndex{iOct, i, j, k, bx, by, bz};
        }
      }

      KOKKOS_INLINE_FUNCTION
      size_t extent( int i) const
      {
        return U.extent(i);
      }

      KOKKOS_INLINE_FUNCTION
      id2index_t get_fm() const
      {
        return fm;
      }

      static CellArray_impl create_same_size(const std::string& name, const CellArray_impl& base_array )
      {
        return CellArray_impl{
          DataArrayBlock( name, base_array.U.extent(0), base_array.U.extent(1), base_array.U.extent(2) ),
          base_array.bx , base_array.by, base_array.bz, base_array.fm
        };
      }

    protected:
      View_t U;      
      uint32_t bx, by, bz;
      id2index_t fm;
  };

  using CellArray = CellArray_impl<DataArrayBlock>;  
};

} //namespace muscl_block
} //namespace dyablo