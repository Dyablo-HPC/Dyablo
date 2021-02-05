#pragma once 

#include "shared/kokkos_shared.h"
#include "Kokkos_Atomic.hpp"
#include "Kokkos_Array.hpp"
#include "shared/enums.h"
#include "muscl_block/foreach_cell/AMRBlockForEachCell_Base.h"


namespace dyablo{
namespace muscl_block{

class InterfaceFlags
{
public :
  using BitMask = uint16_t;
  using FlagArrayBlock = Kokkos::View<BitMask*>;
  using CellIndex = typename AMRBlockForeachCell_Base::CellIndex;
  
  InterfaceFlags() = default; 
  InterfaceFlags( const InterfaceFlags& interface_flag ) = default; 
  InterfaceFlags& operator=( const InterfaceFlags& interface_flag ) = default; 
  InterfaceFlags( uint32_t nbOcts ) 
    : flags("Interface flags", nbOcts) 
  {}

  /// Sets all flags to 0 for octant iOct
  KOKKOS_INLINE_FUNCTION void resetFlags(uint32_t iOct) const
  {
    flags(iOct) = INTERFACE_NONE;
  }

  /**
   * Set flag to signify that neighbor along face iface is bigger to true
   * @param iOct local octant
   * @param iface face index (same as for PABLO's findNeighbours())
   **/
  KOKKOS_INLINE_FUNCTION void setFaceBigger( uint32_t iOct, uint8_t iface ) const
  {
    Kokkos::atomic_or(&flags(iOct) , static_cast<BitMask>(1 << (iface + 6)));
  }

  /// Set flag to signify that neighbor along face iface is smaller to true
  KOKKOS_INLINE_FUNCTION void setFaceSmaller( uint32_t iOct, uint8_t iface ) const
  {
    Kokkos::atomic_or(&flags(iOct) , static_cast<BitMask>(1 << (iface)));
  }

  /**
   * Check if neighbor along face iface is bigger
   * @param iOct local cell (in non ghosted block)
   * @param iface face index (same as for PABLO's findNeighbours())
   **/
  KOKKOS_INLINE_FUNCTION bool isFaceBigger( const CellIndex& iOct, uint8_t iface ) const
  {
    return isEdgeCell(iOct, iface) && (flags(iOct.iOct) & (1 << (iface + 6)));
  }
  
  /// Check if neighbor along face iface is smaller
  KOKKOS_INLINE_FUNCTION bool isFaceSmaller( const CellIndex& iOct, uint8_t iface ) const
  {
    return isEdgeCell(iOct, iface) && (flags(iOct.iOct) & (1<<iface));
  }

  /// Check if neighbor along face iface is non-conformal (i.e. neighbor has a different size)
  KOKKOS_INLINE_FUNCTION bool isFaceNonConformal( const CellIndex& iOct, uint8_t iface ) const
  {
    return isFaceBigger(iOct, iface) || isFaceSmaller(iOct, iface);
  }
  /// Check if neighbor along face iface is conformal (i.e. neighbor has same size)
  KOKKOS_INLINE_FUNCTION bool isFaceConformal( const CellIndex& iOct, uint8_t iface ) const
  {
    return !isFaceNonConformal(iOct, iface);
  }

private :
  FlagArrayBlock flags;

  /// Check if cell is on the edge of the block corresponding to iface
  KOKKOS_INLINE_FUNCTION bool isEdgeCell( const CellIndex& iOct, uint8_t iface ) const
  {
    // Compute pos in block
    uint32_t bx = iOct.bx;
    uint32_t by = iOct.by;
    uint32_t px = iOct.i;
    uint32_t py = iOct.j;
    uint32_t pz = iOct.k;
    // uint32_t i = iOct.iCell;
    // uint32_t pz = i/(bx*by);
    // uint32_t py = (i - pz*bx*by)/bx;
    // uint32_t px = i - py*bx - pz*bx*by;
    Kokkos::Array<uint32_t, 3> pos = {px,py,pz};
    Kokkos::Array<uint32_t, 3> blockSizes = {bx,by,iOct.bz};
    // Compute face index + side
    uint8_t iface_dir = iface / 2;
    uint8_t iface_side = iface % 2;

    // ex : iface = FACE_LEFT  : px == 0
    //      iface = FACE_RIGHT : px == bx-1
    return pos[iface_dir] == ( iface_side * (blockSizes[iface_dir]-1) );
  }
};

} // namespace muscl_block
} // namespace dyablo