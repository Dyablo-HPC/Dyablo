#pragma once

#include "muscl_block/foreach_cell/AMRBlockForEachCell_Base.h"

namespace dyablo {
namespace muscl_block {  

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

} // namespace muscl_block
} // namespace dyablo
