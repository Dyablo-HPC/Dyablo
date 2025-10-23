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

struct GhostCommPair {
  GhostCommunicator minimal;
  GhostCommunicator blockwide;
};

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

namespace mesh_utils
{

  /**
 * @brief Propagates and accumulates values up the multigrid tree hierarchy.
 * 
 * Starting from a fine cell, this function recursively walks up the multigrid tree 
 * to its coarser ancestors (up to a specified level), applying a decaying contribution 
 * to corresponding fields in each parent cell. It uses atomic additions to safely accumulate 
 * values in parallel computations.
 * 
 * This function is typically used during restriction operations.
 * 
 * @tparam N The number of fields to process.
 * 
 * @param U[in,out] Field accessor used to read and update field values.
 * @param iCell[in,out] The current cell index (will be updated as it walks up the tree).
 * @param iter_space[in] The iteration space that defines the shape of the grid.
 * @param level_stop[in] The target (coarsest) level to stop accumulation.
 * @param level_start[in] The starting (finest) level to begin accumulation.
 * @param factor_init[in] Initial contribution values for each field.
 * @param factor_decay[in] The factor by which contributions decay at each level.
 * @param iFields[in] Array of field indices corresponding to each value in `factor_init`.
 */
  template <size_t N>
  KOKKOS_INLINE_FUNCTION
  void accumulate_up_tree(
      const UserData_fields::FieldAccessor& U,
      CellIndex& iCell,
      const Shape_t& iter_space,
      const level_t level_stop,
      const level_t level_start,
      const Kokkos::Array<real_t, N>& factor_init,
      const real_t factor_decay,
      const Kokkos::Array<int, N>& iFields)
  {
    CellIndex iCell_p;
    Kokkos::Array<real_t, N> factor = factor_init;
    for (level_t level_diff(0); level_diff < level_start - level_stop; level_diff++)
    {
      iCell_p = iCell.getParent(iter_space);
      for (size_t i(0ul); i < N; i++)
      {
        Kokkos::atomic_add(&U.at(iCell_p, iFields[i]), factor[i]);
        factor[i] *= factor_decay;
      }
      iCell = std::move(iCell_p);
    }
  }

  /**
 * @brief Performs multigrid restriction from finer to coarser grid levels.
 * 
 * This method transfers data from finer (child) cells to coarser (parent) cells across
 * the specified multigrid levels using the restriction operator. It accumulates contributions 
 * from child cells into their corresponding parent cells. Only non-ghost cells are considered
 * for restriction.
 * 
 * The restriction operation supports applying to leaf, intermediate, or both types of cells, 
 * determined by the `target` template parameter.
 * 
 * @tparam target Specifies the target cell types to apply the restriction to 
 *         (LEAVES, INTERMEDIATES, or BOTH).
 * @tparam Integer_t The type used for indexing field components.
 * @tparam N The number of field components being restricted.
 * 
 * @param level_stop The coarsest grid level (restriction target).
 * @param level_start The finest grid level (restriction source).
 * @param iFields_children Array of field indices to restrict from (fine level).
 * @param iFields_parents Array of field indices to restrict to (coarse level).
 */
  template< Target target, typename Array, typename Integer_t, size_t N >
  void restriction_from_children(const ForeachCell& foreach_cell, Array& U, Array& Uintermediate, const OctreeByLevel octree_by_level, const level_t level_stop, const level_t level_start, const Kokkos::Array<Integer_t, N>& iFields_children, const Kokkos::Array<Integer_t, N>& iFields_parents) 
  {
    if constexpr (target > Target::BOTH)
      static_assert(target <= Target::BOTH, "Restriction only supports LEAVES, INTERMEDIATES or BOTH targets");

    const auto iter_space = Uintermediate.getShape();
    constexpr real_t inv_ns = 1./8.; 
    constexpr bool nonGhosts = false;
    constexpr bool Leaves = false;
    constexpr bool Intermediates = true;

    if constexpr (target == Target::LEAVES || target == Target::BOTH)
    {
      const auto octs = octree_by_level.get_subview_octs<Target::LEAVES>(level_start);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>( "Restrict", iter_space, octs,
        KOKKOS_LAMBDA( CellIndex& iCell)
      {
        Kokkos::Array<real_t, N> factor_init;
        for (size_t i(0ul); i < N; i++)
          factor_init[i] = U.at(iCell, iFields_children[i]) * inv_ns;

        accumulate_up_tree(Uintermediate, iCell, iter_space, level_stop, level_start, factor_init, inv_ns, iFields_parents);
      }); 
    }
    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH) 
    {
      const auto octs_intermediate = octree_by_level.get_subview_octs<Target::INTERMEDIATES>(level_start);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Restrict", iter_space, octs_intermediate,
        KOKKOS_LAMBDA( CellIndex& iCell)
      {
        Kokkos::Array<real_t, N> factor_init;
        for (size_t i(0ul); i < N; i++)
          factor_init[i] = Uintermediate.at(iCell, iFields_children[i]) * inv_ns;

        accumulate_up_tree(Uintermediate, iCell, iter_space, level_stop, level_start, factor_init, inv_ns, iFields_parents);
      }); 
    }
  }


  /**
   * @brief Copies multiple field components from source to destination across multigrid levels.
   * 
   * This method transfers data between specified field components (e.g., solution, residual)
   * within a range of multigrid levels. Copy operations are selectively applied to different
   * categories of grid cells (leaves, intermediates, ghosts) based on the `target` template parameter.
   * 
   * @tparam target Specifies which cell types (e.g., leaves, intermediates, ghosts) to process.
   * @tparam T The type used to index field components.
   * @tparam N The number of field components to copy.
   * @param level_min The minimum grid level to include.
   * @param level_max The maximum grid level to include.
   * @param iFields_src Array of field indices from which to copy.
   * @param iFields_dst Array of field indices to which to copy.
   */
  template <Target target, typename Array, typename T, size_t N>
  void copy_fields(const ForeachCell& foreach_cell, Array& U, Array& Uintermediate, const OctreeByLevel octree_by_level, const level_t level_min, const level_t level_max, const Kokkos::Array<T, N>& iFields_src, const Kokkos::Array<T, N>& iFields_dst)
  {
    const auto iter_space = Uintermediate.getShape();
    constexpr bool nonGhosts = false;
    constexpr bool Ghosts = true;
    constexpr bool Leaves = false;
    constexpr bool Intermediates = true;

    if constexpr (target == Target::LEAVES || target == Target::BOTH || target == Target::ALL_LEAVES || target == Target::ALL) 
    {
      const auto octs = octree_by_level.get_subview_octs<Target::LEAVES>(level_min, level_max);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Fill leaves", iter_space, octs,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          U.at(iCell, iFields_dst[i]) = U.at(iCell, iFields_src[i]);
      });
    }
    
    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
    {
      const auto octs_intermediate = octree_by_level.get_subview_octs<Target::INTERMEDIATES>(level_min, level_max);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Fill intermediates", iter_space, octs_intermediate,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          Uintermediate.at(iCell, iFields_dst[i]) = Uintermediate.at(iCell, iFields_src[i]);
      });
    }

    if constexpr (target == Target::GHOST_LEAVES || target == Target::BOTH_GHOSTS || target == Target::ALL_LEAVES || target == Target::ALL) 
    {
      const auto octs = octree_by_level.get_subview_octs<Target::GHOST_LEAVES>(level_min, level_max);
      foreach_cell.foreach_cell_in_octants<Ghosts, Leaves>("Fill ghost leaves", iter_space, octs,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          U.at(iCell, iFields_dst[i]) = U.at(iCell, iFields_src[i]);
      });
    }

    if constexpr (target == Target::GHOST_INTERMEDIATES || target == Target::BOTH_GHOSTS || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
    {
      const auto octs_intermediate = octree_by_level.get_subview_octs<Target::GHOST_INTERMEDIATES>(level_min, level_max);
      foreach_cell.foreach_cell_in_octants<Ghosts, Intermediates>("Fill ghost intermediates", iter_space, octs_intermediate,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          Uintermediate.at(iCell, iFields_dst[i]) = Uintermediate.at(iCell, iFields_src[i]);
      });
    }

  };


  /**
   * @brief Fill specified multigrid fields with given values over a range of grid levels.
   * 
   * This templated function sets the values of selected fields on either leaf cells,
   * intermediate cells, or their ghost counterparts, within a specified level range.
   * 
   * The function supports multiple target cell sets defined by the `target` template parameter:
   * - LEAVES: Regular leaf cells
   * - INTERMEDIATES: Intermediate cells
   * - GHOST_LEAVES: Ghost cells associated with leaves
   * - GHOST_INTERMEDIATES: Ghost cells associated with intermediates
   * - BOTH and BOTH_GHOSTS: Combinations of the above
   * - ALL, ALL_LEAVES, ALL_INTERMEDIATES: Convenience aliases to cover multiple categories
   * 
   * For each targeted cell set and level range, the corresponding fields indexed by `iFields`
   * are set to the corresponding values from `values`.
   * 
   * @tparam target       The target cell type(s) to fill (e.g., LEAVES, INTERMEDIATES, BOTH, etc.)
   * @tparam Integer_t    Integer type for field indices
   * @tparam Real_t       Numeric type for field values
   * @tparam N            Number of fields to fill
   * 
   * @param[in] min_level Minimum grid level to fill (inclusive)
   * @param[in] max_level Maximum grid level to fill (inclusive)
   * @param[in] iFields   Array of field indices specifying which fields to fill
   * @param[in] values    Array of values corresponding to each field index
   * 
   * @note This function modifies the internal data arrays `pdata->U` and `pdata->Uintermediate` 
   *       directly by writing the specified values.
   */
  template <Target target, typename Array, typename Integer_t, typename Real_t, size_t N>
  void fill_fields(const ForeachCell& foreach_cell, Array& U, Array& Uintermediate, const OctreeByLevel octree_by_level, const level_t min_level, const level_t max_level, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<Real_t, N>& values)
  {
    const auto iter_space = Uintermediate.getShape();
    const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
    constexpr bool nonGhosts = false;
    constexpr bool Ghosts = true;
    constexpr bool Leaves = false;
    constexpr bool Intermediates = true;

    if constexpr (target == Target::LEAVES || target == Target::BOTH || target == Target::ALL_LEAVES || target == Target::ALL) 
    {
      const auto octs = octree_by_level.get_subview_octs<Target::LEAVES>(min_level, max_level);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Fill leaves", iter_space, octs,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          U.at(iCell, iFields[i]) = values[i];
      });
    }
    
    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
    {
      const auto octs_intermediate = octree_by_level.get_subview_octs<Target::INTERMEDIATES>(min_level, max_level);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Fill intermediates", iter_space, octs_intermediate,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          Uintermediate.at(iCell, iFields[i]) = values[i];
      });
    }

    if constexpr (target == Target::GHOST_LEAVES || target == Target::BOTH_GHOSTS || target == Target::ALL_LEAVES || target == Target::ALL) 
    {
      const auto octs = octree_by_level.get_subview_octs<Target::GHOST_LEAVES>(min_level, max_level);
      foreach_cell.foreach_cell_in_octants<Ghosts, Leaves>("Fill ghost leaves", iter_space, octs,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          U.at(iCell, iFields[i]) = values[i];
      });
    }

    if constexpr (target == Target::GHOST_INTERMEDIATES || target == Target::BOTH_GHOSTS || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
    {
      const auto octs_intermediate = octree_by_level.get_subview_octs<Target::GHOST_INTERMEDIATES>(min_level, max_level);
      foreach_cell.foreach_cell_in_octants<Ghosts, Intermediates>("Fill ghost intermediates", iter_space, octs_intermediate,
        KOKKOS_LAMBDA(const CellIndex & iCell)
      {
        for (size_t i(0ul); i < N; i++)
          Uintermediate.at(iCell, iFields[i]) = values[i];
      });
    }
  }

  /**
 * @brief Retrieve the solution value from a neighboring cell.
 * 
 * This function returns the solution value of a neighboring cell 
 * for a given intermediate cell. It first attempts to access the neighbor 
 * using intermediate data. If the neighbor lies on a different level, 
 * it retrieves the solution from the main data array instead.
 * 
 * @tparam Array_t Type of the data arrays.
 * 
 * @param U[in] Main data array containing solution values.
 * @param Uintermediate[in] Intermediate data array containing solution values for finer resolutions.
 * @param iCell[in] Index of the current cell for which the neighbor is being queried.
 * @param iter_space[in] The spatial domain describing the valid index region.
 * @param offset[in] Offset used to determine the relative position of the neighbor.
 * 
 * @return The solution value at the neighboring cell.
 */
  template< typename Array_t, typename Integer_t >
  KOKKOS_INLINE_FUNCTION
  real_t get_neighbor_value(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Shape_t& iter_space, const CellIndex::offset_t offset, const Integer_t Ifield)
  {
    const CellIndex iCell_n = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
    return iCell_n.iOct.isIntermediate ? Uintermediate.at( iCell_n, Ifield ) : U.at( iCell_n, Ifield ); 
  }

  /**
   * @brief Perform first-order prolongation (interpolation) from parent cells.
   * 
   * @tparam target Specifies whether to apply the prolongation to LEAVES, INTERMEDIATES, BOTH, or ALL relevant cell types.
   * 
   * @param level The level from which the child (fine) cells will receive interpolated data from their parent (coarser) cells.
   */
  template< typename Array_t, typename Integer_t >
  KOKKOS_INLINE_FUNCTION
  real_t prolongation_from_children_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Shape_t& iter_space, const Integer_t Ifield) 
  {
    constexpr real_t f0(27.0 / 64.0);
    constexpr real_t f1(9.0 / 64.0);
    constexpr real_t f2(3.0 / 64.0);
    constexpr real_t f3(1.0 / 64.0);

    const int8_t shift_x = 2u * (iCell.i % 2u) - 1u;
    const int8_t shift_y = 2u * (iCell.j % 2u) - 1u;
    const int8_t shift_z = 2u * (iCell.k % 2u) - 1u;
    const level_t level_p = level - 1;
    // Get coarse cell values to interpolate from
    CellIndex iCell_p = iCell.getParent(iter_space);
    iCell_p.status = CellIndex::LOCAL_TO_BLOCK;
    const real_t tmp000 = Uintermediate.at( iCell_p, Isolution );
    const real_t tmp001 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {0, 0, shift_z}, Ifield);
    const real_t tmp010 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {0, shift_y, 0}, Ifield);
    const real_t tmp100 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, 0, 0}, Ifield);
    const real_t tmp011 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {0, shift_y, shift_z}, Ifield);
    const real_t tmp101 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, 0, shift_z}, Ifield);
    const real_t tmp110 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, shift_y, 0}, Ifield);
    const real_t tmp111 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, shift_y, shift_z}, Ifield);
    // Interpolate
    const real_t result =  f0*tmp000
        + f1 * (tmp001 + tmp010 + tmp100)
        + f2 * (tmp011 + tmp101 + tmp110)
        + f3 * tmp111;
    return result;
  }

  /**
   * @brief Perform first-order prolongation (interpolation) from parent cells.
   * 
   * @tparam target Specifies whether to apply the prolongation to LEAVES, INTERMEDIATES, BOTH, or ALL relevant cell types.
   * 
   * @param level The level from which the child (fine) cells will receive interpolated data from their parent (coarser) cells.
   */
  template <Target target, typename Array, typename Integer_t>
  void prolongation_from_children(const ForeachCell& foreach_cell, Array& U, Array& Uintermediate, const OctreeByLevel octree_by_level, const level_t level, const Integer_t Ifield) 
  {
    const auto iter_space = Uintermediate.getShape();
    constexpr bool nonGhosts = false;
    constexpr bool Leaves = false;
    constexpr bool Intermediates = true;

    if constexpr (target == Target::LEAVES || target == Target::BOTH || target == Target::ALL_LEAVES || target == Target::ALL) 
    {
      const auto octs = octree_by_level.template get_subview_octs<Target::LEAVES>(level);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>( "Prolongation", iter_space, octs,
        KOKKOS_LAMBDA( const CellIndex& iCell)
      {
        const real_t result = prolongation_from_children_kernel(U, Uintermediate, level, iCell, iter_space, Ifield);
        U.at(iCell, Ifield) += result;
      }); 
    }

    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
    {
      const auto octs_intermediate = octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Prolongation", iter_space, octs_intermediate,
        KOKKOS_LAMBDA( const CellIndex& iCell)
      {
        const real_t result = prolongation_from_children_kernel(U, Uintermediate, level, iCell, iter_space, Ifield);
        Uintermediate.at(iCell, Ifield) += result;
      }); 
    }
  }

  template <Target target, class GhostComm >
  void exchange_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm)
  {
    std::vector<UserData::FieldAccessor::FieldInfo> field_info;
    for(uint8_t i(0); i < exchange_vars.size(); i++)
      field_info.push_back( {exchange_vars[i],i} );

    if constexpr (target == Target::LEAVES || target == Target::BOTH) 
    {
      auto Uexchange = U_.getAccessor(field_info);
      ghost_comm.exchange_ghosts_at_level( U_.getAccessor(field_info), level );
    }
    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH) 
    {
      auto Uexchange = U_.getAccessor_intermediate(field_info);
      ghost_comm.exchange_intermediate_ghosts_at_level( Uexchange, level );
    }
  };

  template <Target target, class GhostComm >
  void reduce_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm)
  {
    std::vector<UserData::FieldAccessor::FieldInfo> field_info;
    for(uint8_t i(0); i < exchange_vars.size(); i++)
      field_info.push_back( {exchange_vars[i],i} );
    
    if constexpr (target == Target::LEAVES || target == Target::BOTH) 
    {
      auto Uexchange = U_.getAccessor(field_info);
      ghost_comm.reduce_ghosts_at_level( Uexchange, level );
    
    }
    if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH) 
    {
      auto Uexchange = U_.getAccessor_intermediate(field_info);
      ghost_comm.reduce_intermediate_ghosts_at_level( Uexchange, level );
    }
  };
  
  inline GhostCommPair make_ghost_comms(ForeachCell& foreach_cell, const Shape_t& iter_space, const level_t global_level_max_found)
  {
    const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
    const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();

    GhostCommunicator ghost_comm_minimal(foreach_cell.get_amr_mesh(), iter_space, 1, mpi_comm);
    GhostCommunicator ghost_comm_blockwide(ghost_comm_minimal);

    DYABLO_ASSERT_KOKKOS_DEBUG(
        iter_space.bx == iter_space.by &&
        iter_space.bx == iter_space.bz &&
        iter_space.bx % 2u == 0u,
        "Wrong block shape"
    );
    // FIXME: Right now, provides partial comms for minimal leaves, and minimal/blockwide for intermediates 
    ghost_comm_minimal.init_intermediates(foreach_cell.get_amr_mesh(), iter_space, 1, mpi_comm);
    ghost_comm_blockwide.init_intermediates(foreach_cell.get_amr_mesh(), iter_space, iter_space.bx, mpi_comm);

    ghost_comm_minimal.sort_ghosts_by_levels(lmesh, global_level_max_found);
    ghost_comm_blockwide.sort_ghosts_by_levels(lmesh, global_level_max_found);

    ghost_comm_minimal.sort_intermediate_ghosts_by_levels(lmesh, global_level_max_found);
    ghost_comm_blockwide.sort_intermediate_ghosts_by_levels(lmesh, global_level_max_found);

    return {std::move(ghost_comm_minimal), std::move(ghost_comm_blockwide)};
  }

  /**
   * @brief Find max level in octree.
   * 
  */
  struct maxLevels {
    level_t local;
    level_t global;
  };
  inline maxLevels find_max_levels(ForeachCell& foreach_cell)
  {
    const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
    // Get min/max levels
    Kokkos::MinMax<uint32_t>::value_type minmax_result;
    {
      const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
      // Min/max AMR level
      const size_t numOctants = lmesh.getNumOctants();
      Kokkos::parallel_reduce ( " Get min/max level in AMR " , Kokkos::RangePolicy<>(0, numOctants) ,
        KOKKOS_LAMBDA ( const uint32_t iOct , Kokkos::MinMax<uint32_t>::value_type& minmax_result_tmp ) 
      {
        const level_t level_tmp = lmesh.getLevel({iOct, false});
        if ( level_tmp > minmax_result_tmp.max_val ) minmax_result_tmp.max_val = level_tmp;
        if ( level_tmp < minmax_result_tmp.min_val ) minmax_result_tmp.min_val = level_tmp;
      }, Kokkos::MinMax<uint32_t>(minmax_result));
      DYABLO_ASSERT_KOKKOS_DEBUG( minmax_result.max_val <= lmesh.get_level_max(), "Max level found in AMR should not be higher than that stored when building the tree" );
      DYABLO_ASSERT_KOKKOS_DEBUG( minmax_result.min_val == lmesh.get_level_min(), "Min level found in AMR different from coarse level" );
    }

    const level_t local_level_max_found = minmax_result.max_val;
    level_t global_level_max_found;
    mpi_comm.MPI_Allreduce( &local_level_max_found, &global_level_max_found, 1, MpiComm::MPI_Op_t::MAX );
    return {local_level_max_found, global_level_max_found};
  }
}

} //namespace dyablo 
