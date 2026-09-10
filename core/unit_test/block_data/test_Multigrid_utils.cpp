/**
 * \file test_CommGhosts.cpp
 * \author A. Durocher
 * Test intermediate cells computations for full tree
 * 
 * Leaves are filled with cell center positions, intermediate cells are filled with average values from children, 
 * Intermediate cells should have cell center as values.
 */
#include "gtest/gtest.h" 

#include "mpi/ViewCommunicator.h"

#include "amr/AMRmesh.h"
#include "utils/io/AMRMesh_output_vtk.h"

#include "foreach_cell/ForeachCell.h"
#include "foreach_cell/ForeachCell_utils.h"

#include "mpi/GhostCommunicator.h"
#include "utils/config/ConfigMap.h"
#include "mpi/GhostCommunicator_Subset_levels.hpp"
#include "foreach_cell/IterationSpace_levels.hpp"
#include "user_data/FieldAccessor.h"

namespace dyablo {
namespace {

using OctantIndex = LightOctree::OctantIndex;
using CellIndex = ForeachCell::CellIndex;
using CellArray_shape = ForeachCell::CellArray_shape;
using level_t = uint8_t;
using CellIndex = typename ForeachCell::CellIndex;


template <typename T, typename... Ts> 
KOKKOS_INLINE_FUNCTION
static constexpr Kokkos::Array<T, sizeof...(Ts)> kokkos_array(const Ts... vals) 
{
  return Kokkos::Array<T, sizeof...(Ts)>{static_cast<T>(vals)...};
}

template <size_t N>
KOKKOS_INLINE_FUNCTION
void accumulate_up_tree(
    const UserData::FieldAccessor_fulltree& U,
    const LightOctree& lmesh,
    CellIndex& iCell,
    const CellArray_shape& iter_space,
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
    iCell_p = iCell.getParent(lmesh);
    for (size_t i(0ul); i < N; i++)
    {
      Kokkos::atomic_add(&U.at(iCell_p, iFields[i]), factor[i]);
      factor[i] *= factor_decay;
    }
    iCell = std::move(iCell_p);
  }
}

/**
  * @brief Perform restriction from fine to coarse grid levels in the multigrid hierarchy.
  *
  * Transfers data from child (fine) cells to their parent (coarse) cells by averaging and
  * accumulating contributions. The restriction is applied over the specified level range.
  *
  * Operates on leaf, intermediate, or both cell types depending on the `target` template parameter.
  * Only non-ghost cells are processed.
  *
  * @tparam target Target cell type(s) for restriction (LEAVES, INTERMEDIATES, or BOTH).
  * @tparam Array Type of the data container (e.g., Kokkos view or field accessor).
  * @tparam Integer_t Integer type for field indices.
  * @tparam N Number of field components to restrict.
  * @param foreach_cell ForeachCell utility for parallel iteration over octants.
  * @param U Field array for leaf-level data.
  * @param Uintermediate Field array for intermediate-level data.
  * @param octree_by_level Octree data structure organized by level.
  * @param level_stop Coarsest grid level (restriction target).
  * @param level_start Finest grid level (restriction source).
  * @param iFields_children Indices of fine-level fields to restrict from.
  * @param iFields_parents Indices of coarse-level fields to restrict to.
  */
template< typename Array, size_t N >
void restriction_from_children(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level_stop, const level_t level_start, const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{

  const auto iter_space = U.getShape();
  constexpr real_t inv_ns = 1./8.; 
  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_intermediates_ghost = false;

  IterationSpace_levels iterationspace_levels( lmesh, foreach_cell.get_amr_mesh().get_level_max()  );
  auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level_start, U.getShape());
  foreach_cell.foreach_cell("average_parent_cell", iter_space_level,
    KOKKOS_LAMBDA( CellIndex& iCell)
  {
    Kokkos::Array<real_t, N> factor_init;
    for (size_t i(0ul); i < N; i++)
      factor_init[i] = U.at(iCell, iFields_children[i]) * inv_ns;

    accumulate_up_tree(U, lmesh, iCell, iter_space, level_stop, level_start, factor_init, inv_ns, iFields_parents);
  }); 
}

template< typename Array, size_t N >
void restriction_from_parent(const ForeachCell& foreach_cell, Array& U, 
  const LightOctree& lmesh, const level_t level, 
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  constexpr bool without_leaves_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;
  const int ndim = foreach_cell.getDim();

  IterationSpace_levels iterationspace_levels( lmesh, foreach_cell.get_amr_mesh().get_level_max() );
  auto iter_space_level = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell("average_parent_cell", iter_space_level,
    KOKKOS_LAMBDA( CellIndex& iCell)
  {
    Kokkos::Array<real_t, N> tmp;
    for (size_t i = 0; i < N; i++)
      tmp[i] = 0;

    ForeachCell::SearchMode_intermediates search_neighbor_intermediate(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::ASSERT);
    ForeachCell::CellIndex iCell_c0 = iCell.getChildren(lmesh);
    int ns = foreach_sibling( ndim, iCell_c0, search_neighbor_intermediate,
      [&]( const ForeachCell::CellIndex& iCell_c )
    {
      for (size_t i(0); i < N; i++)
        tmp[i] += U.at(iCell_c, iFields_children[i]);
    });

    for (size_t i(0); i < N; i++)
      U.at( iCell, iFields_parents[i] ) = tmp[i]/ns;
  }); 
}

template< typename Array_t, typename View_t, size_t N >
KOKKOS_INLINE_FUNCTION
void restrict_to_nonMPIlevel_from_children_kernel(
  const Array_t& Ua, const CellIndex& iCell, View_t cell_fields, 
  const level_t first_nonMPI_cell_level, const ForeachCell::CellMetaData& cells, 
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children)
{
  constexpr real_t inv_ns = 1./8.;
  const uint32_t nCells_1d = 1 << first_nonMPI_cell_level;
  auto c = cells.getCellCenter( iCell );
  auto size = cells.getCellSize( iCell );
  const Kokkos::Array<uint32_t,3> cell_lc = { 
    static_cast<uint32_t>(Kokkos::floor(c[IX] / size[IX])), 
    static_cast<uint32_t>(Kokkos::floor(c[IY] / size[IY])), 
    static_cast<uint32_t>(Kokkos::floor(c[IZ] / size[IZ])) 
  };
  const Kokkos::Array<uint32_t,3> parent_lc{cell_lc[IX] >> 1, cell_lc[IY] >> 1, cell_lc[IZ] >> 1};
  const uint32_t index_parent_cell = (parent_lc[IZ] * nCells_1d * nCells_1d 
                                    + parent_lc[IY] * nCells_1d 
                                    + parent_lc[IX]);
  for (size_t i(0); i < N; i++)
    Kokkos::atomic_add(&cell_fields(index_parent_cell, iFields_parents[i]), Ua.at(iCell, iFields_children[i]) * inv_ns);                          
}

template< typename Array_t, typename View_t, size_t N >
void restrict_to_nonMPIlevel_from_children(
  const ForeachCell& foreach_cell, const Array_t& Ua, const LightOctree& lmesh, View_t cell_fields, 
  const level_t level_min, const level_t first_nonMPI_cell_level, const ForeachCell::CellMetaData& cells, 
  const Kokkos::Array<int, N>& iFields_parents, const Kokkos::Array<int, N>& iFields_children) 
{
  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  IterationSpace_levels iterationspace_levels( lmesh, foreach_cell.get_amr_mesh().get_level_max() );
  auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_min, Ua.getShape());
  // Restriction from children to parents at level_min-1
  // Better to iterate over Parents? Difficult to find children then...
  foreach_cell.foreach_cell( "Restriction", iter_space_level, 
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    restrict_to_nonMPIlevel_from_children_kernel( Ua, iCell, cell_fields, first_nonMPI_cell_level, cells, iFields_parents, iFields_children );
  });
}

template<typename View_t, typename Integer_t, size_t N>
void restriction_fixed_grid(std::vector<View_t>& cell_fields_per_level, const level_t level, const Kokkos::Array<Integer_t, N>& iFields)
{
  auto& cell_fields_child = cell_fields_per_level[level + 1];
  auto& cell_fields_parent = cell_fields_per_level[level];
  const uint32_t nbCells_1d = 1 << level;
  const uint32_t nbCells_children_1d = 2*nbCells_1d;
  Kokkos::parallel_for("Restriction uniform grid", cell_fields_parent.extent(0),
    KOKKOS_LAMBDA(const uint32_t index)
  { 
    const uint32_t k = index/(nbCells_1d*nbCells_1d);
    const uint32_t j = (index - k*nbCells_1d*nbCells_1d)/nbCells_1d;
    const uint32_t i = index - j*nbCells_1d - k*nbCells_1d*nbCells_1d;

    // Find children indices
    const uint32_t kk = 2*k;
    const uint32_t jj = 2*j;
    const uint32_t ii = 2*i;
    for (uint32_t dz = 0; dz <= 1; dz++)
    for (uint32_t dy = 0; dy <= 1; dy++)
    for (uint32_t dx = 0; dx <= 1; dx++)
    {
      const uint32_t index_child = ((kk + dz) * (nbCells_children_1d) * (nbCells_children_1d)
                                  + (jj + dy) * (nbCells_children_1d)
                                  + (ii + dx));
      constexpr real_t inv_ns = 1./8.;
      for (size_t i = 0; i < N; i++)
        cell_fields_parent(index, iFields[i]) += cell_fields_child(index_child, iFields[i]) * inv_ns;
    }
  });
}

/**
  * @brief Compute interpolated fine-level value from coarse parent cells.
  *
  * Performs first-order prolongation (trilinear interpolation) using the parent
  * and neighboring coarse cells to compute an interpolated value for a fine-level cell.
  *
  * @tparam Array_t Type of data arrays.
  * @tparam Integer_t Integer type for field index.
  * @param U Main data array.
  * @param Uintermediate Intermediate data array.
  * @param level Current grid level.
  * @param iCell Index of the fine cell to interpolate.
  * @param iter_space Iteration space describing the grid.
  * @param Ifield Field index being interpolated.
  * @return Interpolated value for the fine cell.
  */
template< typename Array_t, size_t N >
KOKKOS_INLINE_FUNCTION
Kokkos::Array<real_t, N> cic_interpolation_kernel(const Array_t& U, const LightOctree& lmesh, const ForeachCell::CellMetaData& cells, const level_t level, const CellIndex& iCell, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  const int8_t shift_x = 2u * (iCell.i() % 2u) - 1u;
  const int8_t shift_y = 2u * (iCell.j() % 2u) - 1u;
  const int8_t shift_z = 2u * (iCell.k() % 2u) - 1u;

  // If intermediate, neighbour is at same level. If leaf, neighbour is same level or bigger.
  ForeachCell::SearchMode_intermediates search_neighbor_intermediate(lmesh, ForeachCell::SearchMode_intermediates::BiggerNeighborMode::GETLEAF);

  Kokkos::Array<real_t, N> result;
  for (size_t i = 0; i < N; i++)
    result[i] = 0;

  for( int8_t dk=0; dk<2; dk++ )
  for( int8_t dj=0; dj<2; dj++ )
  for( int8_t di=0; di<2; di++ )
  {
    const real_t f = (0.75 - 0.5*di)*(0.75 - 0.5*dj)*(0.75 - 0.5*dk);
    const int8_t offset_x = di * shift_x;
    const int8_t offset_y = dj * shift_y;
    const int8_t offset_z = dk * shift_z;
    CellIndex iCell_n = iCell.getNeighbor( {offset_x, offset_y, offset_z}, search_neighbor_intermediate );
    auto Ifield_neighbour = (iCell_n.status() == CellIndex::BIGGER) ? Ifields_children : Ifields_parents;

    for (size_t i = 0; i < N; i++)
    {
      real_t cell_value = U.at( iCell_n, Ifield_neighbour[i] );
      // Specific to this unit test. Since we interpolate positions, need to correct for periodicity
      {
        real_t periodic_correction(0);
        auto c = cells.getCellCenter( iCell );
        auto cn = cells.getCellCenter( iCell_n );
        
        if (Kokkos::abs(cn[i] - c[i]) > 0.5)
        {
          periodic_correction = (c[i] - cn[i]) > 0  ? 1 : -1;
        }
        cell_value += periodic_correction;
      }
      // Accumulate result
      result[i] += f * cell_value;
    }
  }
  return result;
}

/**
  * @brief Apply first-order prolongation (interpolation) from coarse to fine levels.
  *
  * Uses parent cell data to interpolate fine-level field values for selected cell types
  * (leaves, intermediates, or both). Operates at the specified level.
  *
  * @tparam target Target cell type(s) for prolongation (LEAVES, INTERMEDIATES, BOTH, etc.).
  * @tparam Array Type of field data array.
  * @tparam Integer_t Integer type for field index.
  * @param foreach_cell ForeachCell utility for iterating through octants.
  * @param U Main field array.
  * @param Uintermediate Intermediate field array.
  * @param octree_by_level Octree structure organized by level.
  * @param level Grid level to apply prolongation at.
  * @param Ifield Field index to interpolate.
  */
template <typename Array, size_t N>
void injection_from_children(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;
  
  // Straight injection from parent (Zeroth order prolongation)
  IterationSpace_levels iterationspace_levels( lmesh, foreach_cell.get_amr_mesh().get_level_max() );
  auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Injection", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    const CellIndex iCell_p = iCell.getParent(lmesh);
    for (size_t i = 0; i < N; i++)
      U.at(iCell, Ifields_children[i]) = U.at( iCell_p, Ifields_parents[i]);
  });
}

template <typename Array, size_t N>
void prolongation(const ForeachCell& foreach_cell, Array& U, const LightOctree& lmesh, const level_t level, const Kokkos::Array<int, N>& Ifields_parents, const Kokkos::Array<int, N>& Ifields_children) 
{
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;
  // First-order prolongation
  IterationSpace_levels iterationspace_levels( lmesh, foreach_cell.get_amr_mesh().get_level_max() );
  auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level, U.getShape());
  foreach_cell.foreach_cell( "Interpolation", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    auto result = cic_interpolation_kernel(U, lmesh, cells, level, iCell, Ifields_parents, Ifields_children);
    for (size_t i = 0; i < N; i++)
      U.at(iCell, Ifields_children[i]) = result[i];
  });
}


template<typename View_t, size_t N>
KOKKOS_INLINE_FUNCTION
Kokkos::Array<real_t,3> prolongation_fixed_grid_kernel(
  View_t cell_fields_parent, const Kokkos::Array<uint32_t,3> idx_child, const level_t level_child_cell, const Kokkos::Array<int, N>& Ifields_parents )
{
  Kokkos::Array<uint32_t, 3> idx_parent{0,0,0}, idx_parent_neighbour{0,0,0};
  Kokkos::Array<uint32_t, 3> shift{0,0,0};
  Kokkos::Array<real_t,3> periodic_conditions{0,0,0};
  Kokkos::Array<real_t,3> results{0,0,0};
  
  const uint32_t nbCells_1d = 1 << level_child_cell;
  const uint32_t nbCells_parents_1d = nbCells_1d >> 1;
  const uint32_t Nm1 = nbCells_1d - 1;
  const uint32_t Nm1_parent = nbCells_parents_1d - 1;

  auto index_parent = [&](const uint32_t i, const uint32_t j, const uint32_t k)
  {
    return k * nbCells_parents_1d * nbCells_parents_1d + j * nbCells_parents_1d + i;
  };

  for (int dir: {IX, IY, IZ})
  {
    idx_parent[dir] = idx_child[dir] >> 1;
    shift[dir] = 2 * (idx_child[dir] % 2) - 1;
    // Take care of BC
    if (idx_child[dir] == 0)
    {
      periodic_conditions[dir] = -1;
      idx_parent_neighbour[dir] = Nm1_parent;
    }
    else if ( idx_child[dir] == Nm1)
    {
      periodic_conditions[dir] = 1;
      idx_parent_neighbour[dir] = 0;
    }
    else
    {
      periodic_conditions[dir] = 0;
      idx_parent_neighbour[dir] = idx_parent[dir] + shift[dir]; 
    }
  }

  for (uint32_t dk = 0; dk <= 1; dk++)
  for (uint32_t dj = 0; dj <= 1; dj++)
  for (uint32_t di = 0; di <= 1; di++)
  {
    const real_t f = (0.75 - 0.5*di)*(0.75 - 0.5*dj)*(0.75 - 0.5*dk);
    const uint32_t i = di*idx_parent_neighbour[IX] + (1 - di) * idx_parent[IX];
    const uint32_t j = dj*idx_parent_neighbour[IY] + (1 - dj) * idx_parent[IY];
    const uint32_t k = dk*idx_parent_neighbour[IZ] + (1 - dk) * idx_parent[IZ];
    const uint32_t index_neighbour = index_parent(i,j,k);
    const Kokkos::Array<uint32_t,3> enable_periodic{di,dj,dk};
    for (size_t idir(0); idir < N; idir++)
      results[idir] += f * (cell_fields_parent(index_neighbour, Ifields_parents[idir]) + enable_periodic[idir]*periodic_conditions[idir]);
  }
  return results;
}

template<typename View_t, size_t N>
void prolongation_fixed_grid(std::vector<View_t>& cell_fields_per_level, const level_t level_cell, const Kokkos::Array<int, N>& Ifields_parent, const Kokkos::Array<int, N>& Ifields_children)
{
  auto& cell_fields_child = cell_fields_per_level[level_cell];
  auto& cell_fields_parent = cell_fields_per_level[level_cell-1];
  const real_t nbCells_1d = 1 << level_cell;
  Kokkos::parallel_for("Prolongation uniform grid", cell_fields_child.extent(0),
    KOKKOS_LAMBDA(const uint32_t index)
  { 
    Kokkos::Array<uint32_t, 3> idx_child{0,0,0};
    idx_child[IZ] = index/(nbCells_1d*nbCells_1d);
    idx_child[IY] = (index - idx_child[IZ]*nbCells_1d*nbCells_1d)/nbCells_1d;
    idx_child[IX] = index - idx_child[IY]*nbCells_1d - idx_child[IZ]*nbCells_1d*nbCells_1d;

    auto results = prolongation_fixed_grid_kernel(cell_fields_parent, idx_child, level_cell, Ifields_parent);

    for (size_t i = 0; i < N; i++)
      cell_fields_child(index, Ifields_parent[i]) = results[i];
  });
}

template<typename Array_t, typename View_t, size_t N>
void prolongation_fixed_grid_to_coarse(
  const ForeachCell& foreach_cell, Array_t& U, const LightOctree& lmesh, 
  View_t cell_fields, const level_t level_coarse,
  const Kokkos::Array<int, N>& Ifields_parent, const Kokkos::Array<int, N>& Ifields_children)
{
  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();

  IterationSpace_levels iterationspace_levels( lmesh, foreach_cell.get_amr_mesh().get_level_max() );
  auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_coarse, U.getShape());
  const level_t level_cell = level_coarse + Kokkos::log2(iter_space_level.bx());
  foreach_cell.foreach_cell( "Prolong to coarse leaves", iter_space_level,
    KOKKOS_LAMBDA( const CellIndex& iCell)
  {
    auto c = cells.getCellCenter( iCell );
    auto size = cells.getCellSize( iCell );
    const Kokkos::Array<uint32_t,3> cell_lc = { 
      static_cast<uint32_t>(Kokkos::floor(c[IX] / size[IX])), 
      static_cast<uint32_t>(Kokkos::floor(c[IY] / size[IY])), 
      static_cast<uint32_t>(Kokkos::floor(c[IZ] / size[IZ])) 
    };
    auto results = prolongation_fixed_grid_kernel(cell_fields, cell_lc, level_cell, Ifields_parent);

    for (size_t i = 0; i < N; i++)
      U.at( iCell, Ifields_children[i] ) = results[i];
  });
}


} // namespace
} // namespace dyablo

// ----------------------------------
using namespace dyablo;

std::shared_ptr<AMRmesh> initialise_amr()
{
  int ndim = 3;
  int level_min = 3;
  int level_max = 7;
  std::shared_ptr<AMRmesh> amr_mesh; //solver->amr_mesh 
  {
    amr_mesh = std::make_shared<AMRmesh>(ndim, std::array<bool,3>{true,true,true}, level_min, level_max);

    int local_rank = amr_mesh->getMpiComm().MPI_Comm_rank();

    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1, 1);      
    amr_mesh->adapt();
    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1, 1);      
    amr_mesh->adapt();
    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1, 1);      
    amr_mesh->adapt();
    if( local_rank == 0 )
      amr_mesh->setMarker(amr_mesh->getNumOctants()-1, 1);      
    amr_mesh->adapt();

    amr_mesh->loadBalance(0);
  }
  return amr_mesh;
}

void test_Prolongation_AMR()
{
  using namespace dyablo;

  std::cout << "// =========================================\n";
  std::cout << "// Testing AMR prolongation ...\n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  auto amr_mesh = initialise_amr();
  level_t level_min = amr_mesh->get_level_min();
  level_t level_max = amr_mesh->get_level_max();
  const int mpi_rank = amr_mesh->getMpiComm().MPI_Comm_rank();
  uint32_t bx = 8;
  uint32_t by = 8;
  uint32_t bz = 8;
  ConfigMap configMap ("");
  configMap.getValue<uint32_t>("amr", "bx", bx);
  configMap.getValue<uint32_t>("amr", "by", by);
  configMap.getValue<uint32_t>("amr", "bz", bz);
  
  ForeachCell foreach_cell(*amr_mesh, configMap);  
  UserData U ( configMap, foreach_cell );

  U.new_fields({"dummy", "px", "py", "pz", "px_tmp", "py_tmp", "pz_tmp"} );
  U.new_intermediate_fields( {"px","py","pz", "px_tmp", "py_tmp", "pz_tmp"} );
  enum VarIndex_test{Dummy,Px,Py,Pz,Px_tmp,Py_tmp,Pz_tmp};
  UserData::FieldAccessor_fulltree Ua = U.getAccessor_fulltree( 
    {{"px", Px}, {"py", Py}, {"pz", Pz}, {"px_tmp",Px_tmp}, {"py_tmp",Py_tmp}, {"pz_tmp",Pz_tmp}});

  if (mpi_rank == 0) std::cout << "Initialize User Data..." << std::endl;

  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const LightOctree& lmesh = amr_mesh->getLightOctree();
  
  if (mpi_rank == 0) std::cout << "Initialize Communicators..." << std::endl;

  GhostCommunicator_partial_blocks ghost_communicator_leaves( *amr_mesh, Ua.getShape(), 1, false );
  GhostCommunicator_partial_blocks ghost_communicator_intermediates( *amr_mesh, Ua.getShape(), 1, true );

  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  Subset_levels level_subsets( lmesh, amr_mesh->get_level_max() );
  IterationSpace_levels iterationspace_levels( lmesh, amr_mesh->get_level_max() );

  if (mpi_rank == 0) std::cout << "Initialize Cells at coarse level..." << std::endl;

  { // Initialize U at coarse level
    auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_min, Ua.getShape());
    foreach_cell.foreach_cell( "Init_U", iter_space_level,
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter( iCell );
      Ua.at(iCell, Px) = c[IX];
      Ua.at(iCell, Py) = c[IY];
      Ua.at(iCell, Pz) = c[IZ];
    });
  }

  if (mpi_rank == 0) std::cout << "Prolongation on AMR levels..." << std::endl;

  for( level_t level = level_min+1; level <= level_max; level++ )
  {
    auto subset_level_leaves = level_subsets.getGhostCommunicatorSubset_level(level - 1, ghost_communicator_leaves);
    ghost_communicator_leaves.exchange_ghosts_subset( Ua, subset_level_leaves );
    auto subset_level_intermediates = level_subsets.getGhostCommunicatorSubset_level(level - 1, ghost_communicator_intermediates);
    ghost_communicator_intermediates.exchange_ghosts_subset( Ua, subset_level_intermediates );
    injection_from_children(foreach_cell, Ua, lmesh, level, kokkos_array<int>(Px,Py,Pz), kokkos_array<int>(Px_tmp,Py_tmp,Pz_tmp));
    auto subset_level_leaves2 = level_subsets.getGhostCommunicatorSubset_level(level, ghost_communicator_leaves);
    ghost_communicator_leaves.exchange_ghosts_subset( Ua, subset_level_leaves2 );
    auto subset_level_intermediates2 = level_subsets.getGhostCommunicatorSubset_level(level, ghost_communicator_intermediates);
    ghost_communicator_intermediates.exchange_ghosts_subset( Ua, subset_level_intermediates2 );
    prolongation(foreach_cell, Ua, lmesh, level, kokkos_array<int>(Px_tmp,Py_tmp,Pz_tmp), kokkos_array<int>(Px,Py,Pz));
  }

  if (mpi_rank == 0) std::cout << "Test values..." << std::endl;

  int error_count = 0;
  int total_count = 0;
  ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost> iter_space_with_intermediates(Ua.getShape());
  const uint32_t total_cells = bx * by * bz * (amr_mesh->getNumOctants() + amr_mesh->getNumIntermediates());
  foreach_cell.reduce_cell( "test_values", iter_space_with_intermediates,
    KOKKOS_LAMBDA( ForeachCell::CellIndex& iCell, int& error_count, int& total_count )
  {
    total_count++;
    auto test_equal = [&](real_t a, real_t b)
    {
      //EXPECT_DOUBLE_EQ(a, b);
      if( a != b )
      {
        error_count++;
        printf("%f != %f (level %d, iOct %d ijk %d %d %d)\n", a, b, lmesh.getLevel(iCell.iOct()), iCell.iOct().iOct, iCell.i(), iCell.j(), iCell.k());
      }
    };

    auto pos = cells.getCellCenter(iCell);
    test_equal( pos[IX], Ua.at(iCell, Px) );
    test_equal( pos[IY], Ua.at(iCell, Py) );
    test_equal( pos[IZ], Ua.at(iCell, Pz) );
  }, error_count, total_count);

  EXPECT_EQ(0, error_count);
  EXPECT_EQ(total_cells, total_count);
}

void test_Restriction_AMR()
{
  using namespace dyablo;

  std::cout << "// =========================================\n";
  std::cout << "// Testing AMR restriction ...\n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  auto amr_mesh = initialise_amr();
  level_t level_min = amr_mesh->get_level_min();
  level_t level_max = amr_mesh->get_level_max();
  const int mpi_rank = amr_mesh->getMpiComm().MPI_Comm_rank();
  uint32_t bx = 8;
  uint32_t by = 8;
  uint32_t bz = 8;
  ConfigMap configMap ("");
  configMap.getValue<uint32_t>("amr", "bx", bx);
  configMap.getValue<uint32_t>("amr", "by", by);
  configMap.getValue<uint32_t>("amr", "bz", bz);
  
  ForeachCell foreach_cell(*amr_mesh, configMap);  
  UserData U ( configMap, foreach_cell );

  U.new_fields({"rx","ry","rz"} );
  U.new_intermediate_fields( {"rx","ry","rz"} );
  enum VarIndex_test{Rx,Ry,Rz};
  UserData::FieldAccessor_fulltree Ua = U.getAccessor_fulltree({{"rx",Rx}, {"ry",Ry}, {"rz",Rz}});

  if (mpi_rank == 0) std::cout << "Initialize User Data..." << std::endl;

  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const LightOctree& lmesh = amr_mesh->getLightOctree();
  
  if (mpi_rank == 0) std::cout << "Initialize Communicators..." << std::endl;

  GhostCommunicator_partial_blocks ghost_communicator_leaves( *amr_mesh, Ua.getShape(), 0, false );
  GhostCommunicator_partial_blocks ghost_communicator_intermediates( *amr_mesh, Ua.getShape(), 0, true );
  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_intermediates_ghost = false;

  Subset_levels level_subsets( lmesh, amr_mesh->get_level_max() );

  if (mpi_rank == 0) std::cout << "Initialize leaf cells..." << std::endl;

  { // Initialize leaves
    ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost> iter_space_leaves(Ua.getShape());
    foreach_cell.foreach_cell( "Init_U", iter_space_leaves,
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter( iCell );
      Ua.at(iCell, Rx) = c[IX];
      Ua.at(iCell, Ry) = c[IY];
      Ua.at(iCell, Rz) = c[IZ];
    });
  }

  if (mpi_rank == 0) std::cout << "Restriction on AMR levels..." << std::endl;

  // Apply restriction up to coarse level
  for (level_t level = level_max-1; level >= level_min; level--)
  {
    auto subset_level_leaves = level_subsets.getGhostCommunicatorSubset_level(level + 1, ghost_communicator_leaves);
    ghost_communicator_leaves.exchange_ghosts_subset( Ua, subset_level_leaves );
    auto subset_level_intermediates = level_subsets.getGhostCommunicatorSubset_level(level + 1, ghost_communicator_intermediates);
    ghost_communicator_intermediates.exchange_ghosts_subset( Ua, subset_level_intermediates );
    restriction_from_parent(foreach_cell, Ua, lmesh, level, kokkos_array<int>(Rx,Ry,Rz), kokkos_array<int>(Rx,Ry,Rz));
  }
  if (mpi_rank == 0) std::cout << "Test values..." << std::endl;

  int error_count = 0;
  int total_count = 0;
  ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost> iter_space_with_intermediates(Ua.getShape());
  const uint32_t total_cells = bx * by * bz * (amr_mesh->getNumOctants() + amr_mesh->getNumIntermediates());
  foreach_cell.reduce_cell( "test_values", iter_space_with_intermediates,
    KOKKOS_LAMBDA( ForeachCell::CellIndex& iCell, int& error_count, int& total_count )
  {
    total_count++;
    auto test_equal = [&](real_t a, real_t b)
    {
      //EXPECT_DOUBLE_EQ(a, b);
      if( a != b )
      {
        error_count++;
        printf("%f != %f (level %d, iOct %d ijk %d %d %d)\n", a, b, lmesh.getLevel(iCell.iOct()), iCell.iOct().iOct, iCell.i(), iCell.j(), iCell.k());
      }
    };

    auto pos = cells.getCellCenter(iCell);
    test_equal( pos[IX], Ua.at(iCell, Rx) );
    test_equal( pos[IY], Ua.at(iCell, Ry) );
    test_equal( pos[IZ], Ua.at(iCell, Rz) );
  }, error_count, total_count);

  EXPECT_EQ(0, error_count);
  EXPECT_EQ(total_cells, total_count);
}

void test_Restriction_to_fixed_grid()
{
  using namespace dyablo;

  std::cout << "// =========================================\n";
  std::cout << "// Testing fixed grid restriction ...\n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  auto amr_mesh = initialise_amr();
  level_t level_min = amr_mesh->get_level_min();
  const int mpi_rank = amr_mesh->getMpiComm().MPI_Comm_rank();
  uint32_t bx = 8;
  uint32_t by = 8;
  uint32_t bz = 8;
  ConfigMap configMap ("");
  configMap.getValue<uint32_t>("amr", "bx", bx);
  configMap.getValue<uint32_t>("amr", "by", by);
  configMap.getValue<uint32_t>("amr", "bz", bz);
  
  ForeachCell foreach_cell(*amr_mesh, configMap);  
  UserData U ( configMap, foreach_cell );

  U.new_fields({"rx", "ry", "rz"} );
  U.new_intermediate_fields( {"rx","ry","rz"} );
  enum VarIndex_test{Rx,Ry,Rz,COUNT};
  UserData::FieldAccessor_fulltree Ua = U.getAccessor_fulltree({{"rx", Rx}, {"ry", Ry}, {"rz", Rz}});

  if (mpi_rank == 0) std::cout << "Initialize User Data..." << std::endl;

  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const LightOctree& lmesh = amr_mesh->getLightOctree();
  
  if (mpi_rank == 0) std::cout << "Initialize Communicators..." << std::endl;

  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_ghost = false;

  IterationSpace_levels iterationspace_levels( lmesh, amr_mesh->get_level_max() );

  if (mpi_rank == 0) std::cout << "Initialize Cells at coarse level..." << std::endl;

  { // Initialize U at coarse level
    auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_min, Ua.getShape());
    foreach_cell.foreach_cell( "Init_U", iter_space_level,
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter( iCell );
      Ua.at(iCell, Rx) = c[IX];
      Ua.at(iCell, Ry) = c[IY];
      Ua.at(iCell, Rz) = c[IZ];
    });
  }

  if (mpi_rank == 0) std::cout << "Restriction to fixed grid..." << std::endl;

  // Now restriction on levels < level_min, where no MPI is done (all tasks have the full coarsest grids)
  DYABLO_ASSERT_HOST_DEBUG(bx == by, "bx != by, code below assumes cubic blocks");
  DYABLO_ASSERT_HOST_DEBUG(bx == bz, "bx != bz, code below assumes cubic blocks");
  const level_t first_nonMPI_cell_level = (level_min - 1) + Kokkos::log2( bx );
  const int nCells_1d = 1 << first_nonMPI_cell_level;
  Kokkos::View<real_t**> cell_fields( "cell_fields", nCells_1d*nCells_1d*nCells_1d , VarIndex_test::COUNT );
  // Restriction from coarse to Uniform grid
  restrict_to_nonMPIlevel_from_children( foreach_cell, Ua, lmesh, cell_fields, level_min, first_nonMPI_cell_level, cells, kokkos_array<int>(Rx,Ry,Rz), kokkos_array<int>(Rx,Ry,Rz) );
  // First_mpi_level reduction, common to all tasks
  const MpiComm& mpi_comm = amr_mesh->getMpiComm();
  #ifdef MPI_IS_CUDA_AWARE 
    Kokkos::fence();
    mpi_comm.MPI_Allreduce(cell_fields.data(), cell_fields.data(), cell_fields.size(), MpiComm::MPI_Op_t::SUM);
    Kokkos::fence();
  #else
    auto hostArray = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cell_fields);
    mpi_comm.MPI_Allreduce(hostArray.data(), hostArray.data(), cell_fields.size(), MpiComm::MPI_Op_t::SUM);
    Kokkos::deep_copy(cell_fields, hostArray);
  #endif

  if (mpi_rank == 0) std::cout << "Test fixed grid..." << std::endl;

  int error_count = 0;
  int total_count = 0;
  const uint32_t total_cells = cell_fields.extent(0);
  const real_t h = 1./nCells_1d;
  const real_t half_h = 0.5*h;
  Kokkos::parallel_reduce("Restriction uniform grid", cell_fields.extent(0),
    KOKKOS_LAMBDA(const uint32_t index, int& error_count, int& total_count)
  { 
    total_count++;
    const uint32_t k = index/(nCells_1d*nCells_1d);
    const uint32_t j = (index - k*nCells_1d*nCells_1d)/nCells_1d;
    const uint32_t i = index - j*nCells_1d - k*nCells_1d*nCells_1d;

    const real_t x_center = i * h + half_h;
    const real_t y_center = j * h + half_h;
    const real_t z_center = k * h + half_h;

    auto test_equal = [&](real_t a, real_t b)
    {
      //EXPECT_DOUBLE_EQ(a, b);
      if( a != b )
      {
        error_count++;
        printf("%f != %f\n", a, b);
      }
    };

    test_equal( x_center, cell_fields(index, Rx) );
    test_equal( y_center, cell_fields(index, Ry) );
    test_equal( z_center, cell_fields(index, Rz) );
  }, error_count, total_count);
  EXPECT_EQ(0, error_count);
  EXPECT_EQ(total_cells, total_count); 
}

void test_Restriction_fixed_grid()
{
  std::cout << "// =========================================\n";
  std::cout << "// Testing restriction on fixed grid...\n";
  std::cout << "// =========================================\n";

  enum VarIndex_test{Rx,Ry,Rz,COUNT};
  level_t nlevels = 6;

  std::vector<Kokkos::View<real_t**>> cell_fields_per_level(nlevels+1);
  for (level_t level = 0; level <= nlevels; level++)
  {
    const uint32_t nCells_1d = 1 << level;
    cell_fields_per_level[level] = Kokkos::View<real_t**>( "cell_fields", nCells_1d*nCells_1d*nCells_1d , VarIndex_test::COUNT );
  }

  auto& cell_fields_before_coarse = cell_fields_per_level[nlevels];
  const uint32_t nCells_1d = 1 << nlevels;
  const real_t h = 1./nCells_1d;
  const real_t half_h = 0.5*h;
  Kokkos::parallel_for("Initialise finest fixed grid level", cell_fields_before_coarse.extent(0),
    KOKKOS_LAMBDA(const int index)
  {
    const uint32_t k = index/(nCells_1d*nCells_1d);
    const uint32_t j = (index - k*nCells_1d*nCells_1d)/nCells_1d;
    const uint32_t i = index - j*nCells_1d - k*nCells_1d*nCells_1d;

    const real_t x_center = i * h + half_h;
    const real_t y_center = j * h + half_h;
    const real_t z_center = k * h + half_h;
    cell_fields_before_coarse(index, Rx) = x_center; 
    cell_fields_before_coarse(index, Ry) = y_center; 
    cell_fields_before_coarse(index, Rz) = z_center; 
  });

  for(level_t level = nlevels; level-- > 0;)
    restriction_fixed_grid(cell_fields_per_level, level, kokkos_array<int>(Rx,Ry,Rz));

  int error_count = 0;
  int total_count = 0;
  for(level_t level = 0; level <= nlevels; level++)
  {
    auto& cell_fields = cell_fields_per_level[level];
    const uint32_t total_cells = cell_fields_per_level[level].extent(0);
    const uint32_t nCells_1d = 1 << level;
    const real_t h = 1./nCells_1d;
    const real_t half_h = 0.5*h;
    Kokkos::parallel_reduce("Restriction uniform grid", cell_fields.extent(0),
      KOKKOS_LAMBDA(const uint32_t index, int& error_count, int& total_count)
    { 
      total_count++;
      const uint32_t k = index/(nCells_1d*nCells_1d);
      const uint32_t j = (index - k*nCells_1d*nCells_1d)/nCells_1d;
      const uint32_t i = index - j*nCells_1d - k*nCells_1d*nCells_1d;

      const real_t x_center = i * h + half_h;
      const real_t y_center = j * h + half_h;
      const real_t z_center = k * h + half_h;

      auto test_equal = [&](real_t a, real_t b)
      {
        //EXPECT_DOUBLE_EQ(a, b);
        if( a != b )
        {
          error_count++;
          printf("%f != %f (cell level = %u)\n", a, b, level);
        }
      };

      test_equal( x_center, cell_fields(index, Rx) );
      test_equal( y_center, cell_fields(index, Ry) );
      test_equal( z_center, cell_fields(index, Rz) );
    }, error_count, total_count);
    EXPECT_EQ(0, error_count);
    EXPECT_EQ(total_cells, total_count);  
  }
}

void test_Prolongation_fixed_grid()
{
  std::cout << "// =========================================\n";
  std::cout << "// Testing prolongation on fixed grid...\n";
  std::cout << "// =========================================\n";

  enum VarIndex_test{Px,Py,Pz,COUNT};
  level_t nlevels = 6;

  std::vector<Kokkos::View<real_t**>> cell_fields_per_level(nlevels+1);
  for (level_t level = 0; level <= nlevels; level++)
  {
    const uint32_t nCells_1d = 1 << level;
    cell_fields_per_level[level] = Kokkos::View<real_t**>( "cell_fields", nCells_1d*nCells_1d*nCells_1d , VarIndex_test::COUNT );
  }

  auto& cell_fields_coarsest = cell_fields_per_level[0];
  Kokkos::parallel_for("Copy Restriction to Prolongation field at level 0", cell_fields_coarsest.extent(0),
    KOKKOS_LAMBDA(const int i)
  {
    cell_fields_coarsest(i, Px) = 0.5; 
    cell_fields_coarsest(i, Py) = 0.5; 
    cell_fields_coarsest(i, Pz) = 0.5; 
  });

  for(level_t level = 1; level <= nlevels; level++)
    prolongation_fixed_grid(cell_fields_per_level, level, kokkos_array<int>(Px,Py,Pz), kokkos_array<int>(Px,Py,Pz));

  int error_count = 0;
  int total_count = 0;
  for(level_t level = 0; level <= nlevels; level++)
  {
    auto& cell_fields = cell_fields_per_level[level];
    const uint32_t total_cells = cell_fields_per_level[level].extent(0);
    const uint32_t nCells_1d = 1 << level;
    const real_t h = 1./nCells_1d;
    const real_t half_h = 0.5*h;
    Kokkos::parallel_reduce("Restriction uniform grid", cell_fields.extent(0),
      KOKKOS_LAMBDA(const uint32_t index, int& error_count, int& total_count)
    { 
      total_count++;
      const uint32_t k = index/(nCells_1d*nCells_1d);
      const uint32_t j = (index - k*nCells_1d*nCells_1d)/nCells_1d;
      const uint32_t i = index - j*nCells_1d - k*nCells_1d*nCells_1d;

      const real_t x_center = i * h + half_h;
      const real_t y_center = j * h + half_h;
      const real_t z_center = k * h + half_h;

      auto test_equal = [&](real_t a, real_t b)
      {
        //EXPECT_DOUBLE_EQ(a, b);
        if( a != b )
        {
          error_count++;
          printf("%f != %f (cell level = %u)\n", a, b, level);
        }
      };

      test_equal( x_center, cell_fields(index, Px) );
      test_equal( y_center, cell_fields(index, Py) );
      test_equal( z_center, cell_fields(index, Pz) );
    }, error_count, total_count);
    EXPECT_EQ(0, error_count);
    EXPECT_EQ(total_cells, total_count);  
  }
}


void test_Prolongation_fixed_grid_to_coarse()
{
  using namespace dyablo;

  std::cout << "// ==================================================\n";
  std::cout << "// Testing prolongation from fixed grid to coarse ...\n";
  std::cout << "// ==================================================\n";

  std::cout << "Create mesh..." << std::endl;
  auto amr_mesh = initialise_amr();
  level_t level_min = amr_mesh->get_level_min();
  const int mpi_rank = amr_mesh->getMpiComm().MPI_Comm_rank();
  uint32_t bx = 8;
  uint32_t by = 8;
  uint32_t bz = 8;
  ConfigMap configMap ("");
  configMap.getValue<uint32_t>("amr", "bx", bx);
  configMap.getValue<uint32_t>("amr", "by", by);
  configMap.getValue<uint32_t>("amr", "bz", bz);
  
  ForeachCell foreach_cell(*amr_mesh, configMap);  
  UserData U ( configMap, foreach_cell );

  U.new_fields({"px", "py", "pz"} );
  U.new_intermediate_fields( {"px","py","pz"} );
  enum VarIndex_test{Px,Py,Pz,COUNT};
  UserData::FieldAccessor_fulltree Ua = U.getAccessor_fulltree({{"px", Px}, {"py", Py}, {"pz", Pz}});

  if (mpi_rank == 0) std::cout << "Initialize User Data..." << std::endl;

  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const LightOctree& lmesh = amr_mesh->getLightOctree();
  
  if (mpi_rank == 0) std::cout << "Initialize Communicators..." << std::endl;

  if (mpi_rank == 0) std::cout << "Restriction to fixed grid..." << std::endl;

  // Now restriction on levels < level_min, where no MPI is done (all tasks have the full coarsest grids)
  DYABLO_ASSERT_HOST_DEBUG(bx == by, "bx != by, code below assumes cubic blocks");
  DYABLO_ASSERT_HOST_DEBUG(bx == bz, "bx != bz, code below assumes cubic blocks");
  const level_t first_nonMPI_cell_level = (level_min - 1) + Kokkos::log2( bx );
  const int nCells_1d = 1 << first_nonMPI_cell_level;
  Kokkos::View<real_t**> cell_fields( "cell_fields", nCells_1d*nCells_1d*nCells_1d , VarIndex_test::COUNT );

  if (mpi_rank == 0) std::cout <<"Initialise fixed grid"<<std::endl;

  const real_t h = 1./nCells_1d;
  const real_t half_h = 0.5*h;
  Kokkos::parallel_for("Initialise fixed grid", cell_fields.extent(0),
    KOKKOS_LAMBDA(const int index)
  {
    const uint32_t k = index/(nCells_1d*nCells_1d);
    const uint32_t j = (index - k*nCells_1d*nCells_1d)/nCells_1d;
    const uint32_t i = index - j*nCells_1d - k*nCells_1d*nCells_1d;
    const real_t x_center = i * h + half_h;
    const real_t y_center = j * h + half_h;
    const real_t z_center = k * h + half_h;
    cell_fields(index, Px) = x_center; 
    cell_fields(index, Py) = y_center; 
    cell_fields(index, Pz) = z_center; 
  });

  if (mpi_rank == 0) std::cout<<"Prolongation to coarse grid"<<std::endl;

  prolongation_fixed_grid_to_coarse(foreach_cell, Ua, lmesh, cell_fields, level_min, kokkos_array<int>(Px,Py,Pz), kokkos_array<int>(Px, Py, Pz));

  if (mpi_rank == 0) std::cout << "Test coarse level..." << std::endl;

  int error_count = 0;
  int total_count = 0;

  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_ghost = false;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_intermediates_ghost = false;

  IterationSpace_levels iterationspace_levels( lmesh, amr_mesh->get_level_max() );

  auto iter_space_level_inter = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level_min, Ua.getShape());
  const uint32_t total_cells = bx * by * bz * iter_space_level_inter.iOct_count();
  foreach_cell.reduce_cell( "test_values", iter_space_level_inter,
    KOKKOS_LAMBDA( ForeachCell::CellIndex& iCell, int& error_count, int& total_count )
  {
    total_count++;
    auto test_equal = [&](real_t a, real_t b)
    {
      //EXPECT_DOUBLE_EQ(a, b);
      if( a != b )
      {
        error_count++;
        printf("%f != %f (level %d, iOct %d ijk %d %d %d)\n", a, b, lmesh.getLevel(iCell.iOct()), iCell.iOct().iOct, iCell.i(), iCell.j(), iCell.k());
      }
    };

    auto pos = cells.getCellCenter(iCell);
    test_equal( pos[IX], Ua.at(iCell, Px) );
    test_equal( pos[IY], Ua.at(iCell, Py) );
    test_equal( pos[IZ], Ua.at(iCell, Pz) );
  }, error_count, total_count);
  EXPECT_EQ(0, error_count);
  EXPECT_EQ(total_cells, total_count);
}
/***
 * Fill cells with cell centers, average to parent cells until level_min and check if value is still cell center. 
 * Values are propagated with getParent and atomic_add through the whole local tree, MPI ghosts are then reduced
 ***/
void test_Multigrid_utils()
{
  using namespace dyablo;

  std::cout << "// =========================================\n";
  std::cout << "// Testing FullTree Multigrid utilities ...\n";
  std::cout << "// =========================================\n";

  std::cout << "Create mesh..." << std::endl;
  auto amr_mesh = initialise_amr();
  level_t level_min = amr_mesh->get_level_min();
  level_t level_max = amr_mesh->get_level_max();
  const int mpi_rank = amr_mesh->getMpiComm().MPI_Comm_rank();
  uint32_t bx = 8;
  uint32_t by = 8;
  uint32_t bz = 8;
  ConfigMap configMap ("");
  configMap.getValue<uint32_t>("amr", "bx", bx);
  configMap.getValue<uint32_t>("amr", "by", by);
  configMap.getValue<uint32_t>("amr", "bz", bz);
  
  ForeachCell foreach_cell(*amr_mesh, configMap);  
  UserData U ( configMap, foreach_cell );

  // ICx: Initialised by hand. Px: Prolongated. Rx: Restricted.
  U.new_fields({"px", "dummy", "py", "pz", "px_tmp", "icx", "icy", "icz", "py_tmp", "pz_tmp", "rx", "ry", "rz"} );
  U.new_intermediate_fields( {"px","py","pz", "px_tmp", "py_tmp", "pz_tmp", "icx", "icy", "icz", "rx", "ry", "rz"} );


  enum VarIndex_test{Px,Py,Pz,Px_tmp,Py_tmp,ICx, ICy, ICz,Pz_tmp,Dummy,Rx,Ry,Rz};
  enum VarIndex_grid{Px_grid,Py_grid,Pz_grid,Rx_grid,Ry_grid,Rz_grid, COUNT};

  UserData::FieldAccessor_fulltree Ua = U.getAccessor_fulltree( 
    {{"icx", ICx}, {"icy", ICy}, {"icz", ICz},
    {"px", Px}, {"py", Py}, {"pz", Pz}, 
    {"px_tmp",Px_tmp}, {"py_tmp",Py_tmp}, {"pz_tmp",Pz_tmp},
    {"rx",Rx}, {"ry",Ry}, {"rz",Rz}} );
  
  if (mpi_rank == 0) std::cout << "Initialize User Data..." << std::endl;

  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const LightOctree& lmesh = amr_mesh->getLightOctree();
  
  if (mpi_rank == 0) std::cout << "Initialize Communicators..." << std::endl;

  GhostCommunicator_partial_blocks ghost_communicator_leaves( *amr_mesh, Ua.getShape(), 1, false );
  GhostCommunicator_partial_blocks ghost_communicator_intermediates( *amr_mesh, Ua.getShape(), 1, true );
  GhostCommunicator_partial_blocks ghost_communicator_leaves_children( *amr_mesh, Ua.getShape(), 0, false );
  GhostCommunicator_partial_blocks ghost_communicator_intermediates_children( *amr_mesh, Ua.getShape(), 0, true );

  constexpr bool with_leaves_local = true;
  constexpr bool without_leaves_local = false;
  constexpr bool without_leaves_ghost = false;
  constexpr bool with_intermediates_local = true;
  constexpr bool without_intermediates_local = false;
  constexpr bool without_intermediates_ghost = false;

  Subset_levels level_subsets( lmesh, amr_mesh->get_level_max() );
  IterationSpace_levels iterationspace_levels( lmesh, amr_mesh->get_level_max() );

  if (mpi_rank == 0) std::cout << "Initialize Cells at coarse level..." << std::endl;

  { // Initialize U at coarse level
    auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level_min, Ua.getShape());
    foreach_cell.foreach_cell( "Init_U", iter_space_level,
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter( iCell );
      // Need to initialise Px,Py,Pz, otherwise problems when prolongating at level_min+1 and biggerLeaf neighbours
      // Initialise Rx because we never restrict to leaves
      Ua.at(iCell, ICx) = Ua.at(iCell, Rx) = Ua.at(iCell, Px) = c[IX];
      Ua.at(iCell, ICy) = Ua.at(iCell, Ry) = Ua.at(iCell, Py) = c[IY];
      Ua.at(iCell, ICz) = Ua.at(iCell, Rz) = Ua.at(iCell, Pz) = c[IZ];
    });
    auto iter_space_level_inter = iterationspace_levels.getIterationSpace<without_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost>(level_min, Ua.getShape());
    foreach_cell.foreach_cell( "Init_U", iter_space_level_inter,
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto c = cells.getCellCenter( iCell );
      Ua.at(iCell, ICx) = c[IX];
      Ua.at(iCell, ICy) = c[IY];
      Ua.at(iCell, ICz) = c[IZ];
    });
  }

  if (mpi_rank == 0) std::cout << "Prolongation on AMR levels..." << std::endl;

  for( level_t level = level_min+1; level <= level_max; level++ )
  {
    auto iFields_ics = (level == level_min + 1) ? kokkos_array<int>(ICx,ICy,ICz) : kokkos_array<int>(Px,Py,Pz);
    auto subset_level_leaves = level_subsets.getGhostCommunicatorSubset_level(level - 1, ghost_communicator_leaves);
    ghost_communicator_leaves.exchange_ghosts_subset( Ua, subset_level_leaves );
    auto subset_level_intermediates = level_subsets.getGhostCommunicatorSubset_level(level - 1, ghost_communicator_intermediates);
    ghost_communicator_intermediates.exchange_ghosts_subset( Ua, subset_level_intermediates );
    injection_from_children(foreach_cell, Ua, lmesh, level, iFields_ics, kokkos_array<int>(Px_tmp,Py_tmp,Pz_tmp));
    auto subset_level_leaves2 = level_subsets.getGhostCommunicatorSubset_level(level, ghost_communicator_leaves);
    ghost_communicator_leaves.exchange_ghosts_subset( Ua, subset_level_leaves2 );
    auto subset_level_intermediates2 = level_subsets.getGhostCommunicatorSubset_level(level, ghost_communicator_intermediates);
    ghost_communicator_intermediates.exchange_ghosts_subset( Ua, subset_level_intermediates2 );
    prolongation(foreach_cell, Ua, lmesh, level, kokkos_array<int>(Px_tmp,Py_tmp,Pz_tmp), kokkos_array<int>(Px,Py,Pz));

    // Specific to test
    auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level, Ua.getShape());
    foreach_cell.foreach_cell( "Init_U", iter_space_level,
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      // We never restrict to leaves. So inject value from prolongation
      Ua.at(iCell, Rx) = Ua.at(iCell, Px);
      Ua.at(iCell, Ry) = Ua.at(iCell, Py);
      Ua.at(iCell, Rz) = Ua.at(iCell, Pz);
    });
  }
  // Re-initialise prolongation fields
  {
    auto iter_space_level = iterationspace_levels.getIterationSpace<with_leaves_local, without_leaves_ghost, without_intermediates_local, without_intermediates_ghost>(level_min, Ua.getShape());
    foreach_cell.foreach_cell( "Init_U", iter_space_level,
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      Ua.at(iCell, Px) = 0;
      Ua.at(iCell, Py) = 0;
      Ua.at(iCell, Pz) = 0;
    });
  }

  if (mpi_rank == 0) std::cout << "Restriction on AMR levels..." << std::endl;

  // Apply restriction up to coarse level
  auto subset_level_leaves = level_subsets.getGhostCommunicatorSubset_level(level_max, ghost_communicator_leaves_children);
  ghost_communicator_leaves.exchange_ghosts_subset( Ua, subset_level_leaves );
  auto subset_level_intermediates = level_subsets.getGhostCommunicatorSubset_level(level_max, ghost_communicator_intermediates_children);
  ghost_communicator_intermediates.exchange_ghosts_subset( Ua, subset_level_intermediates );
  restriction_from_parent(foreach_cell, Ua, lmesh, level_max-1, kokkos_array<int>(Rx,Ry,Rz), kokkos_array<int>(Px,Py,Pz));
  for (level_t level = level_max-2; level >= level_min; level--)
  {
    auto subset_level_leaves = level_subsets.getGhostCommunicatorSubset_level(level + 1, ghost_communicator_leaves_children);
    ghost_communicator_leaves.exchange_ghosts_subset( Ua, subset_level_leaves );
    auto subset_level_intermediates = level_subsets.getGhostCommunicatorSubset_level(level + 1, ghost_communicator_intermediates_children);
    ghost_communicator_intermediates.exchange_ghosts_subset( Ua, subset_level_intermediates );
    restriction_from_parent(foreach_cell, Ua, lmesh, level, kokkos_array<int>(Rx,Ry,Rz), kokkos_array<int>(Rx,Ry,Rz));
  }

  
  if (mpi_rank == 0) std::cout << "Restriction to nonMPI level..." << std::endl;

  // Now restriction on levels < level_min, where no MPI is done (all tasks have the full coarsest grids)
  DYABLO_ASSERT_HOST_DEBUG(bx == by, "bx != by, code below assumes cubic blocks");
  DYABLO_ASSERT_HOST_DEBUG(bx == bz, "bx != bz, code below assumes cubic blocks");
  const level_t first_nonMPI_cell_level = (level_min - 1) + Kokkos::log2( bx );

  // Create Uniform grids up to level 0 (for cells)
  std::vector<Kokkos::View<real_t**>> cell_fields_per_level(first_nonMPI_cell_level + 1);
  for (level_t level = 0; level <= first_nonMPI_cell_level; level++)
  {
    const uint32_t nCells_1d = 1 << level;
    cell_fields_per_level[level] = Kokkos::View<real_t**>( "cell_fields", nCells_1d*nCells_1d*nCells_1d , VarIndex_grid::COUNT );
  }

  // Restriction from coarse to Uniform grid
  auto& cell_fields = cell_fields_per_level[first_nonMPI_cell_level];
  restrict_to_nonMPIlevel_from_children( foreach_cell, Ua, lmesh, cell_fields, level_min, first_nonMPI_cell_level, cells, kokkos_array<int>(Rx_grid,Ry_grid,Rz_grid), kokkos_array<int>(Rx,Ry,Rz) );
  // First_mpi_level reduction, common to all tasks
  const MpiComm& mpi_comm = amr_mesh->getMpiComm();
  #ifdef MPI_IS_CUDA_AWARE 
    Kokkos::fence();
    mpi_comm.MPI_Allreduce(cell_fields.data(), cell_fields.data(), cell_fields.size(), MpiComm::MPI_Op_t::SUM);
    Kokkos::fence();
  #else
    auto hostArray = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cell_fields);
    mpi_comm.MPI_Allreduce(hostArray.data(), hostArray.data(), cell_fields.size(), MpiComm::MPI_Op_t::SUM);
    Kokkos::deep_copy(cell_fields_per_level[first_nonMPI_cell_level], hostArray);
  #endif

  if (mpi_rank == 0) std::cout << "Uniform grid restriction..." << std::endl;

  for(level_t level = first_nonMPI_cell_level; level-- > 0;)
    restriction_fixed_grid(cell_fields_per_level, level, kokkos_array<int>(Rx_grid, Ry_grid, Rz_grid));
   
  auto& cell_fields_coarsest = cell_fields_per_level[0];
  Kokkos::parallel_for("Copy Restriction to Prolongation field at level 0", cell_fields_coarsest.extent(0),
    KOKKOS_LAMBDA(const int i)
  {
    cell_fields_coarsest(i, Px_grid) = cell_fields_coarsest(i, Rx_grid); 
    cell_fields_coarsest(i, Py_grid) = cell_fields_coarsest(i, Ry_grid); 
    cell_fields_coarsest(i, Pz_grid) = cell_fields_coarsest(i, Rz_grid); 
  });

  if (mpi_rank == 0) std::cout << "Uniform grid prolongation..." << std::endl;

  for(level_t level = 1; level <= first_nonMPI_cell_level; level++)
    prolongation_fixed_grid(cell_fields_per_level, level, kokkos_array<int>(Px_grid, Py_grid, Pz_grid), kokkos_array<int>(Px_grid, Py_grid, Pz_grid));

  if (mpi_rank == 0) std::cout << "Prolongation from fixed grid to coarse level..." << std::endl;

  auto& cell_fields_before_coarse = cell_fields_per_level[first_nonMPI_cell_level];
  prolongation_fixed_grid_to_coarse(foreach_cell, Ua, lmesh, cell_fields_before_coarse, level_min, kokkos_array<int>(Px_grid, Py_grid, Pz_grid), kokkos_array<int>(Px, Py, Pz));


  if (mpi_rank == 0) std::cout << "Test fixed grid..." << std::endl;

  int error_count = 0;
  int total_count = 0;
  for(level_t level = 0; level <= first_nonMPI_cell_level; level++)
  {
    auto& cell_fields = cell_fields_per_level[level];
    const uint32_t total_cells = cell_fields_per_level[level].extent(0);
    const uint32_t nCells_1d = 1 << level;
    const real_t h = 1./nCells_1d;
    const real_t half_h = 0.5*h;
    Kokkos::parallel_reduce("Restriction uniform grid", cell_fields.extent(0),
      KOKKOS_LAMBDA(const uint32_t index, int& error_count, int& total_count)
    { 
      total_count++;
      const uint32_t k = index/(nCells_1d*nCells_1d);
      const uint32_t j = (index - k*nCells_1d*nCells_1d)/nCells_1d;
      const uint32_t i = index - j*nCells_1d - k*nCells_1d*nCells_1d;

      const real_t x_center = i * h + half_h;
      const real_t y_center = j * h + half_h;
      const real_t z_center = k * h + half_h;

      auto test_equal = [&](real_t a, real_t b)
      {
        //EXPECT_DOUBLE_EQ(a, b);
        if( a != b )
        {
          error_count++;
          printf("%f != %f (cell level = %u)\n", a, b, level);
        }
      };

      test_equal( x_center, cell_fields(index, Px_grid) );
      test_equal( y_center, cell_fields(index, Py_grid) );
      test_equal( z_center, cell_fields(index, Pz_grid) );
      test_equal( x_center, cell_fields(index, Rx_grid) );
      test_equal( y_center, cell_fields(index, Ry_grid) );
      test_equal( z_center, cell_fields(index, Rz_grid) );
    }, error_count, total_count);
    EXPECT_EQ(0, error_count);
    EXPECT_EQ(total_cells, total_count);  
  }

  if (mpi_rank == 0) std::cout << "Test Dyablo grid..." << std::endl;

  error_count = 0;
  total_count = 0;
  ForeachCell::IterationSpace_fullArray_impl<with_leaves_local, without_leaves_ghost, with_intermediates_local, without_intermediates_ghost> iter_space_with_intermediates(Ua.getShape());
  const uint32_t total_cells = bx * by * bz * (amr_mesh->getNumOctants() + amr_mesh->getNumIntermediates());
  foreach_cell.reduce_cell( "test_values", iter_space_with_intermediates,
    KOKKOS_LAMBDA( ForeachCell::CellIndex& iCell, int& error_count, int& total_count )
  {
    total_count++;
    auto test_equal = [&](real_t a, real_t b)
    {
      //EXPECT_DOUBLE_EQ(a, b);
      if( a != b )
      {
        error_count++;
        printf("%f != %f (level %d, iOct %d ijk %d %d %d)\n", a, b, lmesh.getLevel(iCell.iOct()), iCell.iOct().iOct, iCell.i(), iCell.j(), iCell.k());
      }
    };

    auto pos = cells.getCellCenter(iCell);
    auto level = lmesh.getLevel(iCell.iOct());
    test_equal( pos[IX], Ua.at(iCell, Px) );
    test_equal( pos[IY], Ua.at(iCell, Py) );
    test_equal( pos[IZ], Ua.at(iCell, Pz) );
    // Restriction can only be done at level < level_max
    if (level < level_max)
    {
      test_equal( pos[IX], Ua.at(iCell, Rx) );
      test_equal( pos[IY], Ua.at(iCell, Ry) );
      test_equal( pos[IZ], Ua.at(iCell, Rz) );
    }    
  }, error_count, total_count);

  EXPECT_EQ(0, error_count);
  EXPECT_EQ(total_cells, total_count);
}

TEST(dyablo, test_Prolongation_AMR)
{
  using namespace dyablo;
  test_Prolongation_AMR();
}

TEST(dyablo, test_Restriction_AMR)
{
  using namespace dyablo;
  test_Restriction_AMR();
}

TEST(dyablo, test_Restriction_to_fixed_grid)
{
  using namespace dyablo;
  test_Restriction_to_fixed_grid();
}

TEST(dyablo, test_Restriction_fixed_grid)
{
  using namespace dyablo;
  test_Restriction_fixed_grid();
}

TEST(dyablo, test_Prolongation_fixed_grid)
{
  using namespace dyablo;
  test_Prolongation_fixed_grid();
}

TEST(dyablo, test_Prolongation_fixed_grid_to_coarse)
{
  using namespace dyablo;
  test_Prolongation_fixed_grid_to_coarse();
}

TEST(dyablo, test_Multigrid_utils)
{
  using namespace dyablo;
  test_Multigrid_utils();
}