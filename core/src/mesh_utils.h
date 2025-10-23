#pragma once

#include <memory>

#include "kokkos_shared.h"
#include "FieldManager.h"
#include "amr/LightOctree.h"
#include "gravity/GravitySolver_base.h"
#include "mpi/GhostCommunicator.h"
#include "gravity/GravitySolver_multigrid.h"

class Timers;
class ConfigMap;

namespace dyablo {

enum class Target {
  LEAVES,
  INTERMEDIATES,
  BOTH,
  GHOST_LEAVES,
  GHOST_INTERMEDIATES,
  BOTH_GHOSTS,
  ALL_LEAVES,
  ALL_INTERMEDIATES,
  ALL,
};

using level_t = uint8_t;
using Shape_t = UserData_fields::FieldView_t::Shape_t;
using CellIndex = typename ForeachCell::CellIndex;

class OctreeByLevel{
public:
  OctreeByLevel() = default;
  OctreeByLevel(const LightOctree& lmesh, const int mpi_rank) :
    mpi_rank(mpi_rank),
    octs_per_level(),
    octs_intermediate_per_level(),
    ghosts_per_level(),
    ghosts_intermediate_per_level(),
    octs_per_level_count(),
    octs_intermediate_per_level_count(),
    ghosts_per_level_count(),
    ghosts_intermediate_per_level_count()
  {
    count_octants_per_level( lmesh );
    sort_octants_per_level( lmesh );
  }
  ~OctreeByLevel() = default;

  void set_rank(const int rank) { this->mpi_rank = rank; }
  /**
   * @brief Sort and count Leaf and Intermediate (+ ghosts) octants per AMR level.
   * 
   * This function sort and counts leaf and intermediate octants,
   * ghosts, and intermediate ghosts per level in the adaptive mesh refinement (AMR) mesh.
   * The counts are stored in pdata arrays for later use.
   * 
   * @param[in] lmesh The LightOctree object representing the AMR mesh.
   */
  void sort_octants_per_level(const LightOctree& lmesh) 
  {
    const level_t level_max = lmesh.get_level_max();
    const level_t nlevel = level_max + 1;
    // Count number of octs and ghosts in AMR per level
    const uint32_t numOcts = lmesh.getNumOctants();
    const uint32_t numIntermediateOcts = lmesh.getNumIntermediateOctants();
    const uint32_t numGhosts = lmesh.getNumGhosts();
    const uint32_t numIntermediateGhosts = lmesh.getNumIntermediateGhosts();


    Kokkos::View<uint32_t*> octs_per_level("octs_per_level", numOcts);
    Kokkos::View<uint32_t*> octs_intermediate_per_level("octs_intermediate_per_level", numIntermediateOcts);
    Kokkos::View<uint32_t*> ghosts_per_level("ghosts_per_level", numGhosts);
    Kokkos::View<uint32_t*> ghosts_intermediate_per_level("ghosts_intermediate_per_level", numIntermediateGhosts);

    uint32_t numOcts_tmp(0u), numIntermediateOcts_tmp(0u), numGhosts_tmp(0u), numIntermediateGhosts_tmp(0u);
    for (level_t ilevel = 0; ilevel < nlevel; ilevel++) 
    {
      uint32_t numOcts_local(0u), numIntermediateOcts_local(0u), numGhosts_local(0u), numIntermediateGhosts_local(0u);
      Kokkos::parallel_scan( "Count number of octs per level", Kokkos::RangePolicy<>(0, numOcts),
        KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
      {
        const level_t level = lmesh.getLevel({iOct, false, false});
        if (level == ilevel)
        {
          if (final) octs_per_level(ilist + numOcts_tmp) = iOct;
          ilist++;
        }
      }, numOcts_local);
      Kokkos::parallel_scan( "Count number of intermediate octs per level", Kokkos::RangePolicy<>(0, numIntermediateOcts),
        KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
      {
        const level_t level = lmesh.getLevel({iOct, false, true});
        if (level == ilevel)
        {
          if (final) octs_intermediate_per_level(ilist + numIntermediateOcts_tmp) = iOct;
          ilist++;
        }
      }, numIntermediateOcts_local);
      Kokkos::parallel_scan( "Count number of ghosts per level", Kokkos::RangePolicy<>(0, numGhosts),
        KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
      {
        const level_t level = lmesh.getLevel({iOct, true, false});
        if (level == ilevel)
        {
          if (final) ghosts_per_level(ilist + numGhosts_tmp) = iOct;
          ilist++;
        }
      }, numGhosts_local);
      Kokkos::parallel_scan( "Count number of intermediate ghosts per level", Kokkos::RangePolicy<>(0, numIntermediateGhosts),
        KOKKOS_LAMBDA( const uint32_t iOct, uint32_t& ilist, bool final )
      {
        const level_t level = lmesh.getLevel({iOct, true, true});
        if (level == ilevel)
        {
          if (final) ghosts_intermediate_per_level(ilist + numIntermediateGhosts_tmp) = iOct;
          ilist++;
        }
      }, numIntermediateGhosts_local);
      numOcts_tmp += numOcts_local;
      numIntermediateOcts_tmp += numIntermediateOcts_local;
      numGhosts_tmp += numGhosts_local;
      numIntermediateGhosts_tmp += numIntermediateGhosts_local;
    }
    DYABLO_ASSERT_KOKKOS_DEBUG( numOcts_tmp == numOcts, "Number of octants per level is not correct");
    DYABLO_ASSERT_KOKKOS_DEBUG( numIntermediateOcts_tmp == numIntermediateOcts, "Number of intermediate octants per level is not correct");
    DYABLO_ASSERT_KOKKOS_DEBUG( numGhosts_tmp == numGhosts, "Number of ghosts per level is not correct");
    DYABLO_ASSERT_KOKKOS_DEBUG( numIntermediateGhosts_tmp == numIntermediateGhosts, "Number of intermediate ghosts per level is not correct");
    this->octs_per_level = octs_per_level;
    this->octs_intermediate_per_level = octs_intermediate_per_level;
    this->ghosts_per_level = ghosts_per_level;
    this->ghosts_intermediate_per_level = ghosts_intermediate_per_level;
  }

  /**
   * @brief Count the number of Leaf and Intermediate (+ ghosts) octants per AMR level.
   * 
   * This function counts how many octants (leaf, intermediate, ghosts, intermediate ghosts)
   * exist per level in the adaptive mesh refinement (AMR) mesh. It uses Kokkos parallel
   * operations to perform atomic increments of counters per level and prints out the counts.
   * 
   * @param[in] lmesh The LightOctree object representing the AMR mesh.
   */
  void count_octants_per_level(const LightOctree& lmesh) 
  // Count number of Leaf and Intermediate (+ ghosts) octs in AMR
  {
    const level_t level_max = lmesh.get_level_max();
    const level_t nlevels = level_max + 1;
    Kokkos::View<uint32_t*> octs_per_level_count("octs_per_level", nlevels+1);
    Kokkos::View<uint32_t*> octs_intermediate_per_level_count("octs_intermediate_per_level", nlevels+1);
    Kokkos::View<uint32_t*> ghosts_per_level_count("ghosts_per_level", nlevels+1);
    Kokkos::View<uint32_t*> ghosts_intermediate_per_level_count("ghosts_intermediate_per_level", nlevels+1);
    Kokkos::deep_copy(octs_per_level_count, 0);
    Kokkos::deep_copy(octs_intermediate_per_level_count, 0);
    Kokkos::deep_copy(ghosts_per_level_count, 0);
    Kokkos::deep_copy(ghosts_intermediate_per_level_count, 0);


    // Count number of octs and ghosts in AMR per level
    const int numOcts = lmesh.getNumOctants();
    const int numIntermediateOcts = lmesh.getNumIntermediateOctants();
    const int numGhosts = lmesh.getNumGhosts();
    const int numIntermediateGhosts = lmesh.getNumIntermediateGhosts();
    Kokkos::parallel_for( "Count number of octs per level", Kokkos::RangePolicy<>(0, numOcts),
      KOKKOS_LAMBDA( const uint32_t iOct )
    {
      const level_t level = lmesh.getLevel({iOct, false, false});
      Kokkos::atomic_add( &octs_per_level_count(level), 1 );
    }
    );
    Kokkos::parallel_for( "Count number of intermediate octs per level", Kokkos::RangePolicy<>(0, numIntermediateOcts),
      KOKKOS_LAMBDA( const uint32_t iOct )
    {
      const level_t level = lmesh.getLevel({iOct, false, true});
      Kokkos::atomic_add( &octs_intermediate_per_level_count(level), 1 );
    }
    );
    Kokkos::parallel_for( "Count number of ghosts per level", Kokkos::RangePolicy<>(0, numGhosts),
      KOKKOS_LAMBDA( const uint32_t iOct )
    {
      const level_t level = lmesh.getLevel({iOct, true, false});
      Kokkos::atomic_add( &ghosts_per_level_count(level), 1 );
    }
    );
    Kokkos::parallel_for( "Count number of intermediate ghosts per level", Kokkos::RangePolicy<>(0, numIntermediateGhosts),
      KOKKOS_LAMBDA( const uint32_t iOct )
    {
      const level_t level = lmesh.getLevel({iOct, true, true});
      Kokkos::atomic_add( &ghosts_intermediate_per_level_count(level), 1 );
    }
    );

    const auto octs_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), octs_per_level_count);
    const auto octs_intermediate_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), octs_intermediate_per_level_count);
    const auto ghosts_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ghosts_per_level_count);
    const auto ghosts_intermediate_per_level_count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ghosts_intermediate_per_level_count);


    for(level_t ilevel(0); ilevel <= level_max; ilevel++)
    { 
      const uint32_t octs = octs_per_level_count_host(ilevel);
      const uint32_t ghosts = ghosts_per_level_count_host(ilevel);
      const uint32_t octs_intermediate = octs_intermediate_per_level_count_host(ilevel);
      const uint32_t ghosts_intermediate = ghosts_intermediate_per_level_count_host(ilevel);
      [[maybe_unused]] const real_t mean_total_nbOctants_per_dimension = Kokkos::floor(Kokkos::cbrt(octs+ghosts+octs_intermediate+ghosts_intermediate));
      [[maybe_unused]] const real_t total_nbOctants_per_dimension = (1U << ilevel);
      DYABLO_ASSERT_KOKKOS_DEBUG( mean_total_nbOctants_per_dimension <= total_nbOctants_per_dimension, "Cannot count more octants per level than there are in the simulation" );
      printf("Rank %d Octree Level %d, octs %u (+ %u) intermediate %u (+ %u)\n", mpi_rank, ilevel, octs, ghosts, octs_intermediate, ghosts_intermediate);
    }

    // Now accumulate
    uint32_t total = 0u;
    Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
      KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
    {
      const uint32_t val = octs_per_level_count(i);
      if (final)
        octs_per_level_count(i) = update ;
      update += val;
    }, total);
    Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
      KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
    {
      const uint32_t val = octs_intermediate_per_level_count(i);
      if (final)
        octs_intermediate_per_level_count(i) = update ;
      update += val;
    }, total);
    Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
      KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
    {
      const uint32_t val = ghosts_per_level_count(i);
      if (final)
        ghosts_per_level_count(i) = update ;
      update += val;
    }, total);
    Kokkos::parallel_scan("Accumulate", Kokkos::RangePolicy<>(0, nlevels + 1) ,
      KOKKOS_LAMBDA (const uint32_t i ,uint32_t& update , bool final ) 
    {
      const uint32_t val = ghosts_intermediate_per_level_count(i);
      if (final)
        ghosts_intermediate_per_level_count(i) = update ;
      update += val;
    }, total);

    this->octs_per_level_count = octs_per_level_count;
    this->octs_intermediate_per_level_count = octs_intermediate_per_level_count;
    this->ghosts_per_level_count = ghosts_per_level_count;
    this->ghosts_intermediate_per_level_count = ghosts_intermediate_per_level_count;

    /* for(level_t ilevel = 0; ilevel <= level_max; ilevel++)
    { 
      const uint32_t octs = octs_per_level_count_host(ilevel);
      const uint32_t ghosts = ghosts_per_level_count_host(ilevel);
      const uint32_t octs_intermediate = octs_intermediate_per_level_count_host(ilevel);
      const uint32_t ghosts_intermediate = ghosts_intermediate_per_level_count_host(ilevel);
      printf("Accumulated, Rank %d Octree Level %d, octs %u (+ %u) intermediate %u (+ %u)\n", mpi_rank, ilevel, octs, ghosts, octs_intermediate, ghosts_intermediate);
    } */
  }
  template <Target target> 
  const Kokkos::View<uint32_t*> get_subview_octs(const level_t level) const
  {return get_subview_octs<target>(level, level);}

  template <Target target> 
  const Kokkos::View<uint32_t*> get_subview_octs(const level_t level_min, const level_t level_max) const
  {
    if constexpr (target == Target::BOTH || target == Target::BOTH_GHOSTS || target == Target::ALL || target == Target::ALL_LEAVES || target == Target::ALL_INTERMEDIATES)
    {
      static_assert(target < Target::BOTH, "Can only select a subiew of one specific target.");
    }

    const auto make_subview = [](const auto& view, const auto& count, const level_t level_min, const level_t level_max) {
      DYABLO_ASSERT_KOKKOS_DEBUG( level_min < count.size(), "Level out of bounds in octs_per_level_count" );
      const auto count_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), count);
      return Kokkos::subview(view, std::make_pair(count_host(level_min), count_host(level_max + 1)));
    };

    if constexpr (target == Target::LEAVES)
    {
      return make_subview(this->octs_per_level, this->octs_per_level_count, level_min, level_max);
    }
    if constexpr (target == Target::INTERMEDIATES)
    {
      return make_subview(this->octs_intermediate_per_level, this->octs_intermediate_per_level_count, level_min, level_max);
    }
    if constexpr (target == Target::GHOST_LEAVES)
    {
      return make_subview(this->ghosts_per_level, this->ghosts_per_level_count, level_min, level_max);
    }
    if constexpr (target == Target::GHOST_INTERMEDIATES)
    {
      return make_subview(this->ghosts_intermediate_per_level, this->ghosts_intermediate_per_level_count, level_min, level_max);
    }
  }
private:
  int mpi_rank;
  Kokkos::View<uint32_t*> octs_per_level;
  Kokkos::View<uint32_t*> octs_intermediate_per_level;
  Kokkos::View<uint32_t*> ghosts_per_level;
  Kokkos::View<uint32_t*> ghosts_intermediate_per_level;
  Kokkos::View<uint32_t*> octs_per_level_count;
  Kokkos::View<uint32_t*> octs_intermediate_per_level_count;
  Kokkos::View<uint32_t*> ghosts_per_level_count;
  Kokkos::View<uint32_t*> ghosts_intermediate_per_level_count;
};


} //namespace dyablo 
