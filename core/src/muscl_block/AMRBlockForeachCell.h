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
      real_t& getField(const CellIndex& iCell, VarIndex field) const;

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

    protected:
      View_t U;      
      uint32_t bx, by, bz;
      id2index_t fm;
  };

  using CellArray = CellArray_impl<DataArrayBlock>;  
  
};

template<>
KOKKOS_INLINE_FUNCTION
real_t& AMRBlockForeachCell_Base::CellArray::getField(const CellIndex& iCell, VarIndex field) const
{
  assert( iCell.bx == bx ); // iCell is not compatible with this array
  assert( iCell.by == by );
  assert( iCell.bz == bz );
  uint32_t i = iCell.i + iCell.j*iCell.bx + iCell.k*iCell.bx*iCell.by;
  return U(i, fm[field], iCell.iOct);
}

class AMRBlockForeachCell_RangePolicy : public AMRBlockForeachCell_Base
{
public:
  AMRBlockForeachCell_RangePolicy(LightOctree lmesh,
                        const ConfigMap& configMap,
                        const HydroParams& params,
                        blockSize_t blockSizes,
                        uint32_t ghostWidth,
                        uint32_t nbOctsPerGroup,
                        uint32_t iGroup) : lmesh(lmesh),
                                    ghostWidth(ghostWidth),
                                    nbOctsPerGroup(nbOctsPerGroup),
                                    iGroup(iGroup)
  {
    bx_i = blockSizes[IX];
    by_i = blockSizes[IY];
    bz_i = params.dimType == TWO_D ? 1 : blockSizes[IZ];

    bx_g = bx_i + 2 * (ghostWidth);
    by_g = by_i + 2 * (ghostWidth);
    bz_g = params.dimType == TWO_D ? 1 : bz_i + 2 * (ghostWidth);

    nbTeams = configMap.getInteger("amr", "nbTeams", 16);

    Lx = params.xmax - params.xmin;
    Ly = params.ymax - params.ymin;
    Lz = params.zmax - params.zmin;
  };

  /**
   * Iterate over cells and apply f for each cell in the domain
   * @param name Name of the Kokkos parallel region
   * @param F ( CellIndex iCell_group, CellIndex iCell_output, real_t dx, real_t dy, real_t dz ) -> void
   *          iCell_group : position in ghosted data
   *          iCell_output : position in output domain (with ghost_size_compute ghosts)
   *          dx, dy, dy : cell size
   * @param ghost_size_compute number of ghosts in iteration space 
   *                           (iCell_output x position in [-ghost_size_compute, bx_i+ghost_size_compute[)
   * 
   * @note for block AMR, only iterate through the cells of the current group (set in the constructor)
   **/
  template<typename F>
  void foreach_subcell( const std::string& name, const F& f, int n_subcell, int ghost_size_compute=0 ) const
  {
    // TRICKY : shadowing this->* to avoid capturing this in the KOKKOS_LAMBDA
    uint32_t nbTeams = this->nbTeams;
    uint32_t iGroup = this->iGroup;
    uint32_t nbOctsPerGroup = this->nbOctsPerGroup;

    uint32_t bx_g = this->bx_g;
    uint32_t by_g = this->by_g;
    uint32_t bz_g = this->bz_g;

    real_t dx_scale = this->Lx / this->bx_i;
    real_t dy_scale = this->Ly / this->by_i;
    real_t dz_scale = this->Lz / this->bz_i;

    const LightOctree& lmesh = this->lmesh;

    //Size of the block to iterate over
    uint32_t bx = this->bx_i + 2*ghost_size_compute;
    uint32_t by = this->by_i + 2*ghost_size_compute;
    uint32_t bz = this->bz_i + 2*ghost_size_compute;
    uint32_t nbCellsPerBlock = bx*by*bz;
    uint32_t ghost_shift = this->ghostWidth - ghost_size_compute;

    uint32_t nbOcts = lmesh.getNumOctants();
    uint32_t nbOctsCurrentGroup = std::min( nbOctsPerGroup, nbOcts-iGroup*nbOctsPerGroup );

    // launch computation
    using team_policy_t = Kokkos::TeamPolicy<Kokkos::IndexType<uint32_t>>;
    Kokkos::parallel_for( name, 
                          nbOctsCurrentGroup*nbCellsPerBlock*n_subcell, 
                          KOKKOS_LAMBDA(uint32_t index)
    {
      uint32_t iOct_local = index/(nbCellsPerBlock*n_subcell);
      uint32_t iOct = iOct_local + iGroup * nbOctsPerGroup;

      uint32_t iSubcell = index - iOct_local*(nbCellsPerBlock*n_subcell);

      uint32_t subcell = iSubcell/nbCellsPerBlock;
      uint32_t iCell = iSubcell%nbCellsPerBlock; 

      // compute dx / dy
      const real_t oct_size = lmesh.getSize({iOct,false});
      const real_t dx = oct_size * dx_scale;
      const real_t dy = oct_size * dy_scale;
      const real_t dz = oct_size * dz_scale;

      // convert index to coordinates in output block
      // index = i + bx * j + bx * by * k
      const uint32_t k = iCell / (bx*by);
      const uint32_t j = (iCell - k*bx*by) / bx;
      const uint32_t i = iCell - k*bx*by - j*bx;
      CellIndex iCell_output = {iOct, iCell, bx, by, bz};

      //Compute position in group octant
      const uint32_t ig = (i + ghost_shift) + bx_g * (j + ghost_shift) + bx_g * by_g * (k + ghost_shift);
      CellIndex iCell_group = {iOct_local, ig, bx_g, by_g, bz_g};
      
      // Call user-defined function
      f(subcell, iCell_group, iCell_output, dx, dy, dz);
    });
  }

  template<typename F>
  void foreach_cell( const std::string& name, const F& f, int ghost_size_compute=0 ) const
  {
    auto f_cell = KOKKOS_LAMBDA(int, CellIndex iCell, CellIndex iCell_non_ghosted, 
                                     real_t dx, real_t dy, real_t dz)
    {
      f(iCell, iCell_non_ghosted, dx, dy, dz);
    };
    foreach_subcell(name, f_cell, 1, ghost_size_compute);
  }

  //! Kokkos-compatible AMR mesh
  LightOctree lmesh;

  //! blockSizes with ghost
  uint32_t bx_g;
  uint32_t by_g;
  uint32_t bz_g;

  //! blockSizes of inner domain
  int32_t bx_i;
  int32_t by_i;
  int32_t bz_i;

  //! total domain size
  real_t Lx, Ly, Lz;

  //! ghost width
  uint32_t ghostWidth;

  //! number of octant per group
  uint32_t nbOctsPerGroup;

  //! integer which identifies a group of octants
  uint32_t iGroup;

  //! Number of Kokkos teams
  uint32_t nbTeams;

};

class AMRBlockForeachCell_TeamVectorOctant : public AMRBlockForeachCell_Base
{
public:
  AMRBlockForeachCell_TeamVectorOctant(LightOctree lmesh,
                        const ConfigMap& configMap,
                        const HydroParams& params,
                        blockSize_t blockSizes,
                        uint32_t ghostWidth,
                        uint32_t nbOctsPerGroup,
                        uint32_t iGroup) : lmesh(lmesh),
                                    ghostWidth(ghostWidth),
                                    nbOctsPerGroup(nbOctsPerGroup),
                                    iGroup(iGroup)
  {
    bx_i = blockSizes[IX];
    by_i = blockSizes[IY];
    bz_i = params.dimType == TWO_D ? 1 : blockSizes[IZ];

    bx_g = bx_i + 2 * (ghostWidth);
    by_g = by_i + 2 * (ghostWidth);
    bz_g = params.dimType == TWO_D ? 1 : bz_i + 2 * (ghostWidth);

    nbTeams = configMap.getInteger("amr", "nbTeams", 16);

    Lx = params.xmax - params.xmin;
    Ly = params.ymax - params.ymin;
    Lz = params.zmax - params.zmin;
  };

  /**
   * Iterate over cells and apply f for each cell in the domain
   * @param name Name of the Kokkos parallel region
   * @param F ( CellIndex iCell_group, CellIndex iCell_output, real_t dx, real_t dy, real_t dz ) -> void
   *          iCell_group : position in ghosted data
   *          iCell_output : position in output domain (with ghost_size_compute ghosts)
   *          dx, dy, dy : cell size
   * @param ghost_size_compute number of ghosts in iteration space 
   *                           (iCell_output x position in [-ghost_size_compute, bx_i+ghost_size_compute[)
   * 
   * @note for block AMR, only iterate through the cells of the current group (set in the constructor)
   **/
  template<typename F>
  void foreach_subcell( const std::string& name, const F& f, int n_subcell, int ghost_size_compute=0 ) const
  {
    // TRICKY : shadowing this->* to avoid capturing this in the KOKKOS_LAMBDA
    uint32_t nbTeams = this->nbTeams;
    uint32_t iGroup = this->iGroup;
    uint32_t nbOctsPerGroup = this->nbOctsPerGroup;

    uint32_t bx_g = this->bx_g;
    uint32_t by_g = this->by_g;
    uint32_t bz_g = this->bz_g;

    real_t dx_scale = this->Lx / this->bx_i;
    real_t dy_scale = this->Ly / this->by_i;
    real_t dz_scale = this->Lz / this->bz_i;

    const LightOctree& lmesh = this->lmesh;

    //Size of the block to iterate over
    uint32_t bx = this->bx_i + 2*ghost_size_compute;
    uint32_t by = this->by_i + 2*ghost_size_compute;
    uint32_t bz = this->bz_i + 2*ghost_size_compute;
    uint32_t nbCellsPerBlock = bx*by*bz;
    uint32_t ghost_shift = this->ghostWidth - ghost_size_compute;

    uint32_t nbOcts = lmesh.getNumOctants();

    // launch computation
    using team_policy_t = Kokkos::TeamPolicy<Kokkos::IndexType<uint32_t>>;
    Kokkos::parallel_for( name, 
                          team_policy_t(nbTeams, Kokkos::AUTO()), 
                          KOKKOS_LAMBDA(team_policy_t::member_type member)
    {
      // iOct must span the range [iGroup*nbOctsPerGroup ,(iGroup+1)*nbOctsPerGroup [
      uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;
      // octant id inside the Ugroup data array
      uint32_t iOct_local = member.league_rank();
      // compute first octant index after current group
      uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup; 

      // for each octant in group
      while (iOct < iOctNextGroup and iOct < nbOcts)
      {
        // compute dx / dy
        const real_t oct_size = lmesh.getSize({iOct,false});
        const real_t dx = oct_size * dx_scale;
        const real_t dy = oct_size * dy_scale;
        const real_t dz = oct_size * dz_scale;

        // for each cell in octant
        Kokkos::parallel_for(
            Kokkos::TeamVectorRange(member, nbCellsPerBlock*n_subcell),
            [&](const uint32_t index_subcell) 
        {
          uint32_t subcell = index_subcell/nbCellsPerBlock;
          uint32_t index = index_subcell%nbCellsPerBlock;         

          // convert index to coordinates in output block
          // index = i + bx * j + bx * by * k
          const uint32_t k = index / (bx*by);
          const uint32_t j = (index - k*bx*by) / bx;
          const uint32_t i = index - k*bx*by - j*bx;
          CellIndex iCell_output = {iOct, index, bx, by, bz};

          //Compute position in group octant
          const uint32_t ig = (i + ghost_shift) + bx_g * (j + ghost_shift) + bx_g * by_g * (k + ghost_shift);
          CellIndex iCell_group = {iOct_local, ig, bx_g, by_g, bz_g};
          
          // Call user-defined function
          f(subcell, iCell_group, iCell_output, dx, dy, dz);
        });
        iOct += nbTeams;
        iOct_local += nbTeams;
      }
    });
  }

  template<typename F>
  void foreach_cell( const std::string& name, const F& f, int ghost_size_compute=0 ) const
  {
    auto f_cell = KOKKOS_LAMBDA(int, CellIndex iCell, CellIndex iCell_non_ghosted, 
                                     real_t dx, real_t dy, real_t dz)
    {
      f(iCell, iCell_non_ghosted, dx, dy, dz);
    };
    foreach_subcell(name, f_cell, 1, ghost_size_compute);
  }

  //! Kokkos-compatible AMR mesh
  LightOctree lmesh;

  //! blockSizes with ghost
  uint32_t bx_g;
  uint32_t by_g;
  uint32_t bz_g;

  //! blockSizes of inner domain
  int32_t bx_i;
  int32_t by_i;
  int32_t bz_i;

  //! total domain size
  real_t Lx, Ly, Lz;

  //! ghost width
  uint32_t ghostWidth;

  //! number of octant per group
  uint32_t nbOctsPerGroup;

  //! integer which identifies a group of octants
  uint32_t iGroup;

  //! Number of Kokkos teams
  uint32_t nbTeams;

};

#define TEAM_SCRATCH_LEVEL 1

class AMRBlockForeachCell_Patch : public AMRBlockForeachCell_Base{
  public: 
    using team_policy_t = Kokkos::TeamPolicy<Kokkos::IndexType<uint32_t>>;
    using team_t = team_policy_t::member_type;

    struct ConstData{
      LightOctree lmesh;
      uint32_t bx_i, by_i, bz_i;
      uint32_t bx_g, by_g, bz_g;
      uint32_t ghostWidth;
      real_t dx_scale, dy_scale, dz_scale;
      size_t shmem_size = 0;
    };

    class Patch{
    private:
      const ConstData& c; //! Data common to all patches
      const team_t member;
      uint32_t iOct_local, iOct_global,iCell_k;

    public:
      using ScratchArray = Kokkos::View<real_t**, Kokkos::DefaultExecutionSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;
      using TmpArray = CellArray_impl<ScratchArray>;

      KOKKOS_INLINE_FUNCTION
      Patch(const ConstData& c, const team_t& member, uint32_t iOct_local, uint32_t iOct_global, uint32_t iCell_k)
      : c(c),
        member(member),
        iOct_local(iOct_local), 
        iOct_global(iOct_global),
        iCell_k(iCell_k)
      {}

      KOKKOS_INLINE_FUNCTION
      TmpArray allocate_scratch( uint32_t gx, uint32_t gy, uint32_t gz, const id2index_t& fm, uint32_t nvars )
      {
        uint32_t bx = c.bx_i + 2*gx;
        uint32_t by = c.by_i + 2*gy;
        uint32_t bz = 1 + 2*gz;
        ScratchArray scratchView(this->member.team_scratch(TEAM_SCRATCH_LEVEL), bx*by*bz, nvars);

        return TmpArray(scratchView, bx, by, bz, fm);
      }
      
      template<typename F>
      KOKKOS_INLINE_FUNCTION
      void foreach_cell(const F& f_cell, int ghost_size_compute=0) const
      {
        uint32_t bx = c.bx_i + 2*ghost_size_compute;
        uint32_t by = c.by_i + 2*ghost_size_compute;
        uint32_t bz_tmp = 1 + 2*ghost_size_compute;
        uint32_t bz_octant = c.bz_i+2*ghost_size_compute;

        // compute dx / dy
        const real_t oct_size = c.lmesh.getSize({iOct_global,false});
        const real_t dx = oct_size * c.dx_scale;
        const real_t dy = oct_size * c.dy_scale;
        const real_t dz = oct_size * c.dz_scale;
        
        Kokkos::parallel_for( Kokkos::TeamVectorRange(member, bx*by*bz_tmp),
                              [&](uint32_t index) 
        {
          uint32_t k_tmp = index/(bx*by);
          uint32_t j = (index - k_tmp*bx*by)/bx;
          uint32_t i = index - j*bx - k_tmp*bx*by; 

          CellIndex iCell_output = {iOct_global, i, j, iCell_k+k_tmp, bx, by, bz_octant};
          CellIndex iCell_tmp = {iOct_global, i, j, k_tmp, bx, by, bz_tmp};
          f_cell(iCell_tmp, iCell_output, dx, dy, dz);
        });

        member.team_barrier();
      }
    };

    void reserve_scratch( uint32_t gx, uint32_t gy, uint32_t gz, uint32_t nvars )
    {
      uint32_t bx = this->cdata.bx_i + 2*gx;
      uint32_t by = this->cdata.by_i + 2*gy;
      uint32_t bz = 1 + 2*gz;
      size_t scratch_size = Patch::ScratchArray::shmem_size(bx*by*bz, nvars);
      this->cdata.shmem_size += scratch_size;
    }

    template<typename F>
    void foreach_patch(const std::string& name, const F& f_patch) const {
      // TRICKY : shadowing this->* to avoid capturing this in the KOKKOS_LAMBDA 

      std::cout << "foreach_patch shmem = " << cdata.shmem_size / 1024. << " Ko / patch" << std::endl;

      const ConstData& cdata = this->cdata;      

      uint32_t nbTeams = this->nbTeams;
      uint32_t iGroup = this->iGroup;
      uint32_t nbOctsPerGroup = this->nbOctsPerGroup;    

      uint32_t nbOcts = cdata.lmesh.getNumOctants();

      // launch computation
      Kokkos::parallel_for( name, 
                            team_policy_t(nbTeams, Kokkos::AUTO())
                                .set_scratch_size(TEAM_SCRATCH_LEVEL, Kokkos::PerTeam(cdata.shmem_size)), 
                            KOKKOS_LAMBDA(team_policy_t::member_type member)
      {
        // iOct must span the range [iGroup*nbOctsPerGroup ,(iGroup+1)*nbOctsPerGroup [
        uint32_t iOct = member.league_rank() + iGroup * nbOctsPerGroup;
        // octant id inside the Ugroup data array
        uint32_t iOct_local = member.league_rank();
        // compute first octant index after current group
        uint32_t iOctNextGroup = (iGroup + 1) * nbOctsPerGroup; 

        // for each octant in group
        while (iOct < iOctNextGroup and iOct < nbOcts)
        {
          for(uint32_t k=0; k<cdata.bz_i; k++)
          {
            Patch patch(cdata, member, iOct_local, iOct, k );
            f_patch(patch);
          }
          iOct += nbTeams;
          iOct_local += nbTeams;
        }       
      });
    }

  AMRBlockForeachCell_Patch(LightOctree lmesh,
                        const ConfigMap& configMap,
                        const HydroParams& params,
                        blockSize_t blockSizes,
                        uint32_t ghostWidth,
                        uint32_t nbOctsPerGroup,
                        uint32_t iGroup) : 
                                    nbOctsPerGroup(nbOctsPerGroup),
                                    iGroup(iGroup)
  {
    cdata.lmesh = lmesh;

    cdata.bx_i = blockSizes[IX];
    cdata.by_i = blockSizes[IY];
    cdata.bz_i = params.dimType == TWO_D ? 1 : blockSizes[IZ];

    cdata.ghostWidth = ghostWidth;

    cdata.bx_g = cdata.bx_i + 2 * (cdata.ghostWidth);
    cdata.by_g = cdata.by_i + 2 * (cdata.ghostWidth);
    cdata.bz_g = params.dimType == TWO_D ? 1 : cdata.bz_i + 2 * (cdata.ghostWidth);

    this->nbTeams = configMap.getInteger("amr", "nbTeams", 16);

    real_t Lx = params.xmax - params.xmin;
    real_t Ly = params.ymax - params.ymin;
    real_t Lz = params.zmax - params.zmin;

    cdata.dx_scale = Lx / cdata.bx_i;
    cdata.dy_scale = Ly / cdata.by_i;
    cdata.dz_scale = Lz / cdata.bz_i;
  };

private:
  ConstData cdata;
  uint32_t nbTeams;
  uint32_t nbOctsPerGroup;
  uint32_t iGroup;

};

template<>
KOKKOS_INLINE_FUNCTION
real_t& AMRBlockForeachCell_Patch::Patch::TmpArray::getField(const AMRBlockForeachCell_Patch::CellIndex& iCell, VarIndex field) const
{
  assert( iCell.bx == bx ); // iCell is not compatible with this array
  assert( iCell.by == by );
  assert( iCell.bz == bz );
  uint32_t i = iCell.i + iCell.j*iCell.bx + iCell.k*iCell.bx*iCell.by;
  return U(i, fm[field]);
}

using AMRBlockForeachCell = AMRBlockForeachCell_Patch;
//using AMRBlockForeachCell = AMRBlockForeachCell_RangePolicy;
//using AMRBlockForeachCell = AMRBlockForeachCell_TeamVectorOctant;

} // namespace muscl_block
} // namespace dyablo
