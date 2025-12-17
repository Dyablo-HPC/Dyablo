#pragma once

#include <memory>

#include "kokkos_shared.h"
#include "FieldManager.h"
#include "amr/LightOctree.h"
#include "gravity/GravitySolver_base.h"
#include "mpi/GhostCommunicator.h"
#include "Multigrid_types.h"
#include "mesh_utils.h"

class Timers;
class ConfigMap;

namespace dyablo {

using CellIndex = typename ForeachCell::CellIndex;

/**
 * @brief Class defining the multigrid scheme 
 */

template<class Theory_impl>
class Multigrid{
public: 
  using level_t = uint8_t;
  using Shape_t = UserData_fields::FieldView_t::Shape_t;
  using Data = typename Theory_impl::Data;
  using Target_t = dyablo::Target;

  Multigrid() = default;
  Multigrid(Theory_impl& theory) : m_theory(theory)
  {pdata = theory.pdata;};
  ~Multigrid() = default;
  // Multigrid 
  void solve(UserData& U_, const GhostCommPair& ghost_comms);
  void vcycle_solve_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms);
  void vcycle_correction_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms);
  void vcycle_solve_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms);
  void vcycle_correction_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms);
  void fcycle_solve_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms);
  void fcycle_correction_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms);
  void fcycle_solve_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms);
  void fcycle_correction_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms);
  void wcycle_solve_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms);
  void wcycle_correction_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms);
  void wcycle_solve_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms);
  void wcycle_correction_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms);
  real_t residual_norm(const level_t level);
  real_t truncation_norm(const level_t level);
  bool check_parents();
  bool check_neighbors();

  template< typename T, size_t N > void reduce_nonMPI_levels(const level_t first_mpi_multigrid_level, const Kokkos::Array<T, N>& iFields);

  template <KernelMode kernel_mode> void smoothing(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal);                 
  template <KernelMode kernel_mode> void operator_stencil(const level_t level);
  template <KernelMode kernel_mode> void residual(const level_t level); 
  template <KernelMode kernel_mode> void gauss_seidel(UserData& U_, const level_t level, const GhostCommunicator& ghost_comm_minimal);
  template <KernelMode kernel_mode, bool is_red> void gauss_seidel_color(const level_t level);
  template <KernelMode kernel_mode, bool isIntermediate_ = (kernel_mode == KernelMode::AMR_CORRECTION), typename Array_t> KOKKOS_INLINE_FUNCTION static void relax_kernel(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  template <KernelMode kernel_mode, typename Array_t> KOKKOS_INLINE_FUNCTION static real_t update_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask = 0.);
  template <KernelMode kernel_mode, typename Array_t> KOKKOS_INLINE_FUNCTION static real_t operator_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask = 0.); 
  template <KernelMode kernel_mode, typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel(real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const ComponentIndex3D dir, const real_t mask = 0.); 
  
  template<typename Array_t> KOKKOS_INLINE_FUNCTION static real_t get_field_value(const Array_t& U, const Array_t& Uintermediate, const CellIndex& iCell, const VarIndex var_index);

  void compute_mask(UserData& U_, const level_t level_min, const level_t level_max, const GhostCommPair& ghost_comms);
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static real_t average_8bigger_neighbors(const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Shape_t& iter_space, ForeachCell::CellIndex::offset_t offset);
  void compute_coarse_fine_transition(level_t level);

private:
  Theory_impl& m_theory;
  std::shared_ptr<Data> pdata;
};

template <typename T, typename... Ts> 
KOKKOS_INLINE_FUNCTION
static constexpr Kokkos::Array<T, sizeof...(Ts)> kokkos_array(const Ts... vals) 
{
  return Kokkos::Array<T, sizeof...(Ts)>{static_cast<T>(vals)...};
}

/**
 * @brief Solves a generic function using the linear Multigrid algorithm
 * 
 * @param[in,out] U_ UserData structure to update
 * @param[in] ghost_comms Minimal Ghost communicator used for MPI ghost data exchanges.
*/
template<class Theory_impl>
void Multigrid<Theory_impl>::solve(UserData& U_, const GhostCommPair& ghost_comms) 
{
  DYABLO_ASSERT_KOKKOS_DEBUG( check_parents(), "Parent check failed" );
  DYABLO_ASSERT_KOKKOS_DEBUG( check_neighbors(), "Neighbors check failed" );

  ForeachCell& foreach_cell = pdata->foreach_cell;
  const int mpi_rank = foreach_cell.get_amr_mesh().getRank();
  const level_t level_coarse = pdata->level_coarse;
  const level_t global_level_max_found = pdata->global_level_max_found;
  const real_t epsilon = pdata->MG_eps;

  if (mpi_rank == 0) printf("Coarse Multigrid\n");

  real_t residual_value = std::numeric_limits<real_t>::max();
  residual<KernelMode::UNIFORM>(level_coarse);
  residual_value = residual_norm(level_coarse);
  if (mpi_rank == 0) printf("Level %d Initial residual %.8e\n", level_coarse, residual_value);

  // Truncation error
  operator_stencil<KernelMode::UNIFORM>(level_coarse);
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level_coarse - 1, level_coarse, kokkos_array<int>(Isolution, Iresidual), kokkos_array<int>(Isolution, Irhs));
  if (pdata->first_mpi_multigrid_level == level_coarse)
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Isolution, Irhs));
  else
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level_coarse - 1, {"rhs", "solution"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level_coarse - 1, {"solution"}, ghost_comms.minimal);
  }
  operator_stencil<KernelMode::UNIFORM>(level_coarse - 1);
  real_t truncation = truncation_norm(level_coarse - 1);
  if (pdata->first_mpi_multigrid_level == level_coarse)
    truncation /= Kokkos::sqrt(foreach_cell.get_amr_mesh().getNproc());
  const real_t threshold = epsilon * truncation;

  do
  { 
    mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, 0, level_coarse - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
    vcycle_solve_coarse(U_, level_coarse, ghost_comms);
    residual<KernelMode::UNIFORM>(level_coarse);
    residual_value = residual_norm(level_coarse);
    if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", level_coarse, residual_value, threshold);
  } while (residual_value > threshold);

  mesh_utils::copy_fields<Target::ALL>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level_coarse, level_coarse, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  
  if (mpi_rank == 0) printf("AMR Multigrid\n");

  for (level_t ilevel = level_coarse+1; ilevel <= global_level_max_found; ilevel++) 
  {
    compute_coarse_fine_transition(ilevel);
    mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, ilevel, Isolution); // TODO: if we keep intermediate levels, maybe just copy?
    mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, ilevel, {"solution"}, ghost_comms.minimal);
    const level_t coarsest_amr_level = std::max(0, ilevel - pdata->mg_amr_level_range - 1);
    compute_mask(U_, coarsest_amr_level, ilevel, ghost_comms);

    // Truncation
    operator_stencil<KernelMode::AMR>(ilevel);
    mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, ilevel - 1, ilevel - 1, kokkos_array<int>(Isolution, Irhs, Iresidual) , kokkos_array<real_t>(0., 0., 0.));
    mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, ilevel - 1, ilevel, kokkos_array<int>(Isolution, Iresidual), kokkos_array<int>(Isolution, Irhs));
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, ilevel - 1, {"rhs", "solution"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, ilevel - 1, {"solution"}, ghost_comms.minimal);
    operator_stencil<KernelMode::AMR_CORRECTION>(ilevel - 1);
    const real_t truncation = truncation_norm(ilevel - 1);
    const real_t threshold = epsilon * truncation;

    do
    { 
      mesh_utils::fill_fields<Target::ALL>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, coarsest_amr_level, ilevel - 1, kokkos_array<int>(Isolution, Iresidual), kokkos_array<real_t>(0., 0.));
      vcycle_solve_amr(U_, ilevel, ilevel, ghost_comms);
      residual<KernelMode::AMR>(ilevel);
      residual_value = residual_norm(ilevel);
      if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", ilevel, residual_value, threshold);
    } while (residual_value > threshold);
    
    mesh_utils::copy_fields<Target::ALL>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, ilevel, ilevel, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  }
}

/**
 * @brief Perform a multigrid V-cycle to solve a solution on a uniform grid at a given level.
 * 
 * This function applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls vcycle_correction_coarse for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the V-cycle.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::vcycle_solve_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else vcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.blockwide);
}

/**
 * @brief Perform a multigrid V-cycle correction on a uniform grid at a given level.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It is called recursively, and by vcycle_solve_coarse.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the V-cycle.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::vcycle_correction_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"res"}, ghost_comms.minimal);  

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else vcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.blockwide);
}


/**
 * @brief Perform a multigrid V-cycle to solve a solution on an Adaptive Mesh Refinement (AMR) hierarchy.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between AMR levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls vcycle_correction_amr for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] current_level The current multigrid AMR level to process.
 * @param[in] finest_level The finest AMR level in the hierarchy.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::vcycle_solve_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (current_level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (current_level >= pdata->first_mpi_multigrid_level);
  const level_t coarsest_amr_level = std::max(0, finest_level - pdata->mg_amr_level_range - 1);

  smoothing<KernelMode::AMR>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::AMR>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else vcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR>(U_, pdata->Npost, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.blockwide); 
}

/**
 * @brief Perform a multigrid V-cycle to solve a solution on an Adaptive Mesh Refinement (AMR) hierarchy.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between AMR levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls vcycle_correction_amr for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] current_level The current multigrid AMR level to process.
 * @param[in] finest_level The finest AMR level in the hierarchy.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::vcycle_correction_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (current_level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (current_level >= pdata->first_mpi_multigrid_level);
  const level_t coarsest_amr_level = std::max(0, finest_level - pdata->mg_amr_level_range - 1);

  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::AMR_CORRECTION>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);

  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else vcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npost, current_level, ghost_comms.minimal);  
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.blockwide); 
}

/**
 * @brief Perform a multigrid F-cycle to solve a solution on a uniform grid at a given level.
 * 
 * This function applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls fcycle_correction_coarse for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the F-cycle.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::fcycle_solve_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else fcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else vcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.blockwide);
}

/**
 * @brief Perform a multigrid F-cycle correction on a uniform grid at a given level.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It is called recursively, and by fcycle_solve_coarse.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the F-cycle.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::fcycle_correction_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"res"}, ghost_comms.minimal);  

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else fcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"res"}, ghost_comms.minimal);  

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else vcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.blockwide);
}

/**
 * @brief Perform a multigrid V-cycle to solve a solution on an Adaptive Mesh Refinement (AMR) hierarchy.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between AMR levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls vcycle_correction_amr for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] current_level The current multigrid AMR level to process.
 * @param[in] finest_level The finest AMR level in the hierarchy.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::fcycle_solve_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (current_level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (current_level >= pdata->first_mpi_multigrid_level);
  const level_t coarsest_amr_level = std::max(0, finest_level - pdata->mg_amr_level_range - 1);

  smoothing<KernelMode::AMR>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::AMR>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"res"}, ghost_comms.minimal);
  
  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else fcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal); 
  residual<KernelMode::AMR>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else vcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR>(U_, pdata->Npost, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.blockwide); 
}

/**
 * @brief Perform a multigrid V-cycle to solve a solution on an Adaptive Mesh Refinement (AMR) hierarchy.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between AMR levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls vcycle_correction_amr for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] current_level The current multigrid AMR level to process.
 * @param[in] finest_level The finest AMR level in the hierarchy.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::fcycle_correction_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (current_level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (current_level >= pdata->first_mpi_multigrid_level);
  const level_t coarsest_amr_level = std::max(0, finest_level - pdata->mg_amr_level_range - 1);

  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::AMR_CORRECTION>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"res"}, ghost_comms.minimal);
  
  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else fcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level, ghost_comms.minimal);  
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal); 
  residual<KernelMode::AMR_CORRECTION>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else vcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npost, current_level, ghost_comms.minimal);  
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.blockwide); 
}

/**
 * @brief Perform a multigrid W-cycle to solve a solution on a uniform grid at a given level.
 * 
 * This function applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls wcycle_correction_coarse for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the W-cycle.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::wcycle_solve_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else wcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else wcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.blockwide);
}

/**
 * @brief Perform a multigrid W-cycle correction on a uniform grid at a given level.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It is called recursively, and by wcycle_solve_coarse.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the W-cycle.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::wcycle_correction_coarse(UserData& U_, const level_t level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"res"}, ghost_comms.minimal);  

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else wcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::UNIFORM>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"res"}, ghost_comms.minimal);  

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);
  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else wcycle_correction_coarse(U_, level - 1, ghost_comms);
    
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.blockwide);
}

/**
 * @brief Perform a multigrid W-cycle to solve a solution on an Adaptive Mesh Refinement (AMR) hierarchy.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between AMR levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls wcycle_correction_amr for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] current_level The current multigrid AMR level to process.
 * @param[in] finest_level The finest AMR level in the hierarchy.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::wcycle_solve_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (current_level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (current_level >= pdata->first_mpi_multigrid_level);
  const level_t coarsest_amr_level = std::max(0, finest_level - pdata->mg_amr_level_range - 1);

  smoothing<KernelMode::AMR>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::AMR>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"res"}, ghost_comms.minimal);
  
  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else wcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal); 
  residual<KernelMode::AMR>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else wcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR>(U_, pdata->Npost, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.blockwide); 
}

/**
 * @brief Perform a multigrid W-cycle to solve a solution on an Adaptive Mesh Refinement (AMR) hierarchy.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between AMR levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. It calls wcycle_correction_amr for recursive correction.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] current_level The current multigrid AMR level to process.
 * @param[in] finest_level The finest AMR level in the hierarchy.
 * @param[in] ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::wcycle_correction_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (current_level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (current_level >= pdata->first_mpi_multigrid_level);
  const level_t coarsest_amr_level = std::max(0, finest_level - pdata->mg_amr_level_range - 1);

  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level, ghost_comms.minimal);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  residual<KernelMode::AMR_CORRECTION>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"res"}, ghost_comms.minimal);
  
  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else wcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level, ghost_comms.minimal);  
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal); 
  residual<KernelMode::AMR_CORRECTION>(current_level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"res"}, ghost_comms.minimal);

  mesh_utils::fill_fields<Target::ALL_INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
  mesh_utils::restriction_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);
  if ( coarsest_amr_level == current_level - 1 ) 
  {
    smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } 
  else wcycle_correction_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  mesh_utils::prolongation_from_children<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, current_level, Isolution);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  smoothing<KernelMode::AMR_CORRECTION>(U_, pdata->Npost, current_level, ghost_comms.minimal);  
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.blockwide); 
}

/**
 * @brief Reduce data on non-MPI multigrid levels by performing MPI_Allreduce sums.
 * 
 * This function performs a reduction operation on data fields over non-MPI multigrid levels,
 * combining data across processes where applicable.
 * 
 * @tparam T Type of elements in the field array.
 * @tparam N Number of fields to reduce.
 * @param[in] first_nonMPI_multigrid_level The first multigrid level without MPI distribution.
 * @param[in] iFields Array of field indices to be reduced.
 */
template<class Theory_impl>
template< typename T, size_t N >
void Multigrid<Theory_impl>::reduce_nonMPI_levels(const level_t first_nonMPI_multigrid_level, const Kokkos::Array<T, N>& iFields) 
{
  constexpr uint32_t num_vars = N; // number of vars for each cell

  auto& Uintermediate = pdata->Uintermediate;
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const auto iter_space = Uintermediate.getShape();
  const uint32_t bx=iter_space.bx, by=iter_space.by, bz=iter_space.bz ;
  const uint32_t nbCellsPerBlock = bx * by * bz;
  const uint32_t ncells_1d = 1u << first_nonMPI_multigrid_level; // Total number of octants at level (first_mpi_multigrid_level - 1)
  const uint32_t nbOcts = ncells_1d*ncells_1d*ncells_1d;
  Kokkos::View<real_t*> deviceArray("deviceArray", nbOcts * nbCellsPerBlock * num_vars);

  Kokkos::parallel_for( "Reduce non-MPI levels", Kokkos::RangePolicy<>(0, nbOcts * nbCellsPerBlock * num_vars),
    KOKKOS_LAMBDA( const uint32_t index )
  {
    const uint32_t idx = index / num_vars;
    const uint32_t ivar = index % num_vars;
    const uint32_t iOct = idx / nbCellsPerBlock;
    const uint32_t iz = iOct/(ncells_1d*ncells_1d);
    const uint32_t iy = (iOct - iz*ncells_1d*ncells_1d)/ncells_1d;
    const uint32_t ix = iOct - iy*ncells_1d - iz*ncells_1d*ncells_1d;
    const auto iOct_cell = lmesh.getiOctIntermediateFromCoordinates(ix, iy, iz, first_nonMPI_multigrid_level);

    // Find cell indices
    const uint32_t index_local = idx%nbCellsPerBlock;
    const uint32_t k = index_local/(bx*by);
    const uint32_t j = (index_local - k*bx*by)/bx;
    const uint32_t i = index_local - j*bx - k*bx*by;

    // Finalise
    const CellIndex iCell {iOct_cell, i, j, k, bx, by, bz};
    deviceArray(index) = Uintermediate.at(iCell, iFields[ivar]);
  });

  #ifdef MPI_IS_CUDA_AWARE 
    Kokkos::fence();
    mpi_comm.MPI_Allreduce(deviceArray.data(), deviceArray.data(), nbOcts * nbCellsPerBlock * num_vars, MpiComm::MPI_Op_t::SUM);
    Kokkos::fence();
  #else
    auto hostArray = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), deviceArray);
    mpi_comm.MPI_Allreduce(hostArray.data(), hostArray.data(), nbOcts * nbCellsPerBlock * num_vars, MpiComm::MPI_Op_t::SUM);
    Kokkos::deep_copy(deviceArray, hostArray);
  #endif

  Kokkos::parallel_for( "Reduce non-MPI levels", Kokkos::RangePolicy<>(0, nbOcts * nbCellsPerBlock * num_vars),
    KOKKOS_LAMBDA( const uint32_t index )
  {
    const uint32_t idx = index / num_vars;
    const uint32_t ivar = index % num_vars;
    const uint32_t iOct = idx / nbCellsPerBlock;
    const uint32_t iz = iOct/(ncells_1d*ncells_1d);
    const uint32_t iy = (iOct - iz*ncells_1d*ncells_1d)/ncells_1d;
    const uint32_t ix = iOct - iy*ncells_1d - iz*ncells_1d*ncells_1d;
    auto iOct_cell = lmesh.getiOctIntermediateFromCoordinates(ix, iy, iz, first_nonMPI_multigrid_level);

    // Find cell indices
    const uint32_t index_local = idx%nbCellsPerBlock;
    const uint32_t k = index_local/(bx*by);
    const uint32_t j = (index_local - k*bx*by)/bx;
    const uint32_t i = index_local - j*bx - k*bx*by;

    // Finalise
    const CellIndex iCell {iOct_cell, i, j, k, bx,by,bz, CellIndex::LOCAL_TO_BLOCK};
    Uintermediate.at(iCell, iFields[ivar]) = deviceArray(index);
  });
}

/**
 * @brief Computes the L2 norm of the residual at a given grid level.
 * 
 * This function calculates the square root of the sum of squared residuals 
 * from both the leaf cells and the intermediate (coarse) cells at a specified multigrid level.
 * It performs parallel reduction over all relevant cells and uses an MPI reduction 
 * to combine values across all processes.
 * 
 * @param[in] level The multigrid level at which the residual norm is computed.
 * 
 * @return The L2 norm of the residual (i.e., sqrt(sum of squares)) at the given level.
 */
template<class Theory_impl>
real_t Multigrid<Theory_impl>::residual_norm(const level_t level)
{
  const auto& U = pdata->U;
  const auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  real_t residual_sqr_leaves(0.), residual_sqr_intermediate(0.);
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
  foreach_cell.reduce_cell_in_octants<nonGhosts, Leaves>("Compute residual norm", iter_space, octs,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_residual_sqr)
  {
    const real_t residual_tmp = U.at(iCell, Iresidual);
    update_residual_sqr += residual_tmp * residual_tmp;
  }, Kokkos::Sum<real_t>(residual_sqr_leaves));
  const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.reduce_cell_in_octants<nonGhosts, Intermediates>("Compute residual norm", iter_space, octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_residual_sqr)
  {
    const real_t residual_tmp = Uintermediate.at(iCell, Iresidual);
    update_residual_sqr += residual_tmp * residual_tmp;
  }, Kokkos::Sum<real_t>(residual_sqr_intermediate));

  real_t residual_sqr = residual_sqr_leaves + residual_sqr_intermediate;
  //printf("residual_sqr_leafs = %e residual_sqr_intermediate = %e\n", residual_sqr_leaves, residual_sqr_intermediate);
  mpi_comm.MPI_Allreduce( &residual_sqr, &residual_sqr, 1, MpiComm::MPI_Op_t::SUM );
  return Kokkos::sqrt(residual_sqr);
}

/**
 * @brief Computes the L2 norm of the truncation at a given grid level.
 * 
 * This function calculates the square root of the sum of squared truncation (residual slot) 
 * from both the intermediate (coarser) cells at a specified multigrid level.
 * It performs parallel reduction over all relevant cells and uses an MPI reduction 
 * to combine values across all processes.
 * 
 * @param[in] level The multigrid level at which the truncation norm is computed.
 * 
 * @return The L2 norm of the truncation (i.e., sqrt(sum of squares)) at the given level.
 */
template<class Theory_impl>
real_t Multigrid<Theory_impl>::truncation_norm(const level_t level)
{
  const auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const MpiComm& mpi_comm = foreach_cell.get_amr_mesh().getMpiComm();
  real_t truncation_sqr(0.);
  constexpr bool nonGhosts = false;
  constexpr bool Intermediates = true;
  const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
  foreach_cell.reduce_cell_in_octants<nonGhosts, Intermediates>("Compute residual norm", Uintermediate.getShape(), octs_intermediate,
    KOKKOS_LAMBDA(const CellIndex & iCell, real_t & update_residual_sqr)
  {
    const real_t truncation_tmp = Uintermediate.at(iCell, Irhs) - Uintermediate.at(iCell, Iresidual);
    update_residual_sqr += truncation_tmp * truncation_tmp;
  }, Kokkos::Sum<real_t>(truncation_sqr));
  mpi_comm.MPI_Allreduce( &truncation_sqr, &truncation_sqr, 1, MpiComm::MPI_Op_t::SUM );
  return Kokkos::sqrt(truncation_sqr);
}

/**
 * @brief Verify access to parent cells for all cells at levels > 0.
 * 
 * This method iterates over all regular and intermediate cells in the data 
 * structure and, for cells with level greater than zero, attempts to 
 * retrieve their parent cell index. The purpose is primarily to check that 
 * parent indexing works correctly without errors. No actual data modification 
 * occurs.
 * 
 * @return Always returns true, indicating completion of the check.
 */
template<class Theory_impl>
bool Multigrid<Theory_impl>::check_parents()
{
  const auto iter_space = pdata->Uintermediate.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const LightOctree& lmesh = foreach_cell.get_amr_mesh().getLightOctree();
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  const level_t level_max = lmesh.get_level_max();
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  for (level_t ilevel(1); ilevel <= level_max; ilevel++)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(ilevel);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Set solution to zero", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const auto lc = lmesh.get_logical_coords(iCell.iOct);
      const auto iCell_p = iCell.getParent(iter_space);
      const auto lcp = lmesh.get_logical_coords(iCell_p.iOct);
      [[maybe_unused]] const bool cond = ( (lc[IX] >> 1u) == lcp[IX] && (lc[IY] >> 1u) == lcp[IY] && (lc[IZ] >> 1u) == lcp[IZ] );
      DYABLO_ASSERT_KOKKOS_DEBUG( cond, "Inconsistency in Child/Parent logical coords" );
    });
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(ilevel);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Set solution to zero", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const auto lc = lmesh.get_logical_coords(iCell.iOct);
      const auto iCell_p = iCell.getParent(iter_space);
      const auto lcp = lmesh.get_logical_coords(iCell_p.iOct); 
      [[maybe_unused]] const bool cond = ( (lc[IX] >> 1u) == lcp[IX] && (lc[IY] >> 1u) == lcp[IY] && (lc[IZ] >> 1u) == lcp[IZ] );
      DYABLO_ASSERT_KOKKOS_DEBUG( cond, "Inconsistency in Child/Parent logical coords" );
    });
  }
  return true;
}

/**
 * @brief Verify access to neighbors cells.
 * 
 * This method iterates over all leaf and intermediate cells in the data 
 * structure and, attempts to 
 * retrieve their neighbors cell index. The purpose is primarily to check that 
 * neighboring indexing works correctly without errors. No actual data modification 
 * occurs.
 * 
 * @return Always returns true, indicating completion of the check.
 */
template<class Theory_impl>
bool Multigrid<Theory_impl>::check_neighbors()
{
  const auto iter_space = pdata->Uintermediate.getShape();
  ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  foreach_cell.foreach_cell( "Test octs", iter_space,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    for (int8_t ix(-1); ix <= 1; ++ix)
    for (int8_t iy(-1); iy <= 1; ++iy)
    for (int8_t iz(-1); iz <= 1; ++iz)
    {
      CellIndex::offset_t offset = {ix, iy, iz};
      [[maybe_unused]] CellIndex iCell_n = iCell.getNeighbor_ghost(offset, iter_space);
    }
  });

  constexpr bool search_intermediate = true;
  foreach_cell.foreach_intermediate_cell( "Test octs", iter_space,
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    for (int8_t ix(-1); ix <= 1; ++ix)
    for (int8_t iy(-1); iy <= 1; ++iy)
    for (int8_t iz(-1); iz <= 1; ++iz)
    {
      CellIndex::offset_t offset = {ix, iy, iz};
      [[maybe_unused]] CellIndex iCell_n = iCell.getNeighbor_ghost<search_intermediate>(offset, iter_space);
    }
  });
  return true;
}


/**
 * @brief Compute and initialize the multigrid mask field over specified levels.
 * 
 * This method sets up the mask values used in the multigrid solver for all relevant
 * grid levels between `level_min` and `level_max`. It initializes mask values on 
 * leaf and intermediate cells, including ghost cells, to support multigrid operations.
 * 
 * The mask is initialized differently for MPI and non-MPI levels, accounting for
 * domain decomposition. The method also performs accumulation and reduction steps
 * across the grid hierarchy to propagate mask values upward through the grid levels.
 * Finally, it manages ghost cell communication to synchronize mask values across MPI ranks.
 * 
 * @param U_               The user data object containing solution fields.
 * @param level_min        The minimum grid level on which to compute the mask.
 * @param level_max        The maximum grid level on which to compute the mask.
 * @param ghost_comms Pair of ghost communicators (blockwide/minimal)
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::compute_mask(UserData& U_, const level_t level_min, const level_t level_max, const GhostCommPair& ghost_comms)
{
  const auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const level_t first_mpi_multigrid_level = pdata->first_mpi_multigrid_level;
  const bool has_non_mpi_levels = (level_min < first_mpi_multigrid_level);
  const level_t level_min_mpi = has_non_mpi_levels ? first_mpi_multigrid_level: level_min;
  constexpr real_t inv_ns(1./8.); 
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  // Initialise mask
  mesh_utils::fill_fields<Target::ALL>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level_max, level_max, kokkos_array<int>(Imask), kokkos_array<real_t>(1));
  mesh_utils::fill_fields<Target::BOTH>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level_min_mpi, level_max - 1, kokkos_array<int>(Imask), kokkos_array<real_t>(-1));
  mesh_utils::fill_fields<Target::BOTH_GHOSTS>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level_min_mpi, level_max - 1, kokkos_array<int>(Imask), kokkos_array<real_t>(0));

  if (has_non_mpi_levels)
  {
    const real_t mpi_size = foreach_cell.get_amr_mesh().getNproc();
    const real_t mask_initial = -1. / mpi_size; // Used to ensure that when reducing over all MPI, we find -1 by default.
    mesh_utils::fill_fields<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, first_mpi_multigrid_level - 1, first_mpi_multigrid_level - 1, kokkos_array<int>(Imask), kokkos_array<real_t>(mask_initial));
    if (level_min <= (first_mpi_multigrid_level - 2))
      mesh_utils::fill_fields<Target::INTERMEDIATES>(foreach_cell, pdata->U, pdata->Uintermediate, pdata->octree_by_level, level_min, first_mpi_multigrid_level - 2, kokkos_array<int>(Imask), kokkos_array<real_t>(0.));    
  }

  // Compute mask on leaves
  const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level_max);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>( "Mask on domain", iter_space, octs,
    KOKKOS_LAMBDA( CellIndex& iCell)
  {
    mesh_utils::accumulate_up_tree(Uintermediate, iCell, iter_space, level_min_mpi - 1, level_max, kokkos_array<real_t>(2.0 * inv_ns), inv_ns, kokkos_array<int>(Imask));
  });
  // Compute mask on intermediate cells
  const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level_max);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Mask on domain", iter_space, octs_intermediate,
    KOKKOS_LAMBDA( CellIndex& iCell)
  {
    mesh_utils::accumulate_up_tree(Uintermediate, iCell, iter_space, level_min_mpi - 1, level_max, kokkos_array<real_t>(2.0 * inv_ns), inv_ns, kokkos_array<int>(Imask));
  });
 
  // Proces non-MPI levels if needed
  if (has_non_mpi_levels)
  {
    reduce_nonMPI_levels(first_mpi_multigrid_level - 1, kokkos_array<int>(Imask));
    if (level_min + 1 < first_mpi_multigrid_level)
    {
      const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(first_mpi_multigrid_level - 1);
      foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Mask on domain", iter_space, octs_intermediate,
        KOKKOS_LAMBDA( CellIndex& iCell)
      {
        mesh_utils::accumulate_up_tree(Uintermediate, iCell, iter_space, level_min, first_mpi_multigrid_level - 1, kokkos_array<real_t>(Uintermediate.at(iCell, Imask) * inv_ns), inv_ns, kokkos_array<int>(Imask));
      });
    }
  }
  // MPI Communications at each level
  for (level_t level(level_max - 1); level >= level_min_mpi; level--) 
  {
    mesh_utils::reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"mask"}, ghost_comms.blockwide);
    mesh_utils::exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"mask"}, ghost_comms.minimal); 
  }
}

/**
 * @brief Interpolates all the contributions at a fine-coarse grid boundary using coarser neighbors.
 *
 * @param[in] level The multigrid level at which we compute the transition.
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::compute_coarse_fine_transition(level_t level)
{
  auto& U = pdata->U;
  const auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const ForeachCell::CellMetaData& cells = foreach_cell.getCellMetaData();
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;

  const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Gravity_mg::compute_coarse_fine_transition", iter_space, octs,
    KOKKOS_LAMBDA(const CellIndex& iCell)
  { 
    for (ComponentIndex3D dir: {IX, IY, IZ})
    for (int16_t side : {-1, +1})
    {
      CellIndex::offset_t offset = {}; offset[dir] = side;
      const CellIndex iCell_n = iCell.getNeighbor_ghost_at_level( level, offset, iter_space);
      
      if (CellIndex::BIGGER == iCell_n.status) 
        U.at(iCell, IP[dir]) = average_8bigger_neighbors(U, Uintermediate, level, iCell, iter_space, offset);
    }
  });
}

/**
 * @brief Interpolates the contribution at a fine-coarse grid boundary using coarser neighbors.
 * 
 * At fine-coarse resolution boundaries, this function reconstructs the value at a finer cell 
 * by averaging over eight surrounding coarser-level neighbors. 
 * 
 * @tparam Array_t Type of the data arrays.
 * 
 * @param[in] U               Data array
 * @param[in] Uintermediate   Intermediate data array
 * @param[in] level           The multigrid level
 * @param[in] iCell           Index of the fine-level cell at which to reconstruct the value.
 * @param[in] iter_space      Grid shape used to compute neighbor positions and bounds.
 * @param[in] offset          Directional offset that determines which neighboring cells to consider.
 * 
 * @return The interpolated value at the fine-coarse boundary cell.
 */
//TODO: Write something similar to prolongation_from_children
template<class Theory_impl>
template< typename Array_t >
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::average_8bigger_neighbors(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Shape_t& iter_space, CellIndex::offset_t offset) 
{
  real_t result(0.);
  uint32_t counter(0u);
  const int8_t offset_x = (!abs(offset[0])); 
  const int8_t offset_y = (!abs(offset[1])); 
  const int8_t offset_z = (!abs(offset[2]));
  constexpr Kokkos::Array<real_t, 4> tmp = {9./32., 3./32., 3./32., 1./32.};
  const CellIndex iCell_parent = iCell.getParent(iter_space);
  const level_t level_p = level - 1;
  for (int8_t i(0); i <= offset_x; i++)
  for (int8_t j(0); j <= offset_y; j++)
  for (int8_t k(0); k <= offset_z; k++)
  {
    for (int8_t l(0); l <= 1; l++)
    {
      const int8_t shift_x = l*offset[IX] + i * (2u*(iCell.i % 2u) - 1u);
      const int8_t shift_y = l*offset[IY] + j * (2u*(iCell.j % 2u) - 1u);
      const int8_t shift_z = l*offset[IZ] + k * (2u*(iCell.k % 2u) - 1u);
      const CellIndex::offset_t shift = {shift_x, shift_y, shift_z};
      result += tmp[counter]*mesh_utils::get_neighbor_value(U, Uintermediate, level_p, iCell_parent, iter_space, shift, Isolution);
    }
    counter++;
  }
  return result; 
}

/**
 * @brief Residual on a uniform grid.
 * 
 * Computes the residual of a Poisson equation on a uniform grid.
 * 
 * @tparam target The target grid cells to operate on (LEAVES, INTERMEDIATES, or BOTH).
 * 
 * @param[in] level The grid level.
 */
template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::residual(const level_t level) 
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (kernel_mode == KernelMode::UNIFORM || kernel_mode == KernelMode::AMR)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Residual", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      U.at(iCell, Iresidual) = U.at(iCell, Irhs) - operator_value;
    });
  }

  if constexpr (kernel_mode == KernelMode::AMR_CORRECTION)
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t mask = Uintermediate.at(iCell, Imask);
      if (mask <= 0.0) return;
      const real_t operator_value = operator_kernel<KernelMode::AMR_CORRECTION>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition, mask);
      Uintermediate.at(iCell, Iresidual) = Uintermediate.at(iCell, Irhs) - operator_value;
    });
  }
  else
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      Uintermediate.at(iCell, Iresidual) = Uintermediate.at(iCell, Irhs) - operator_value;
    });
  }
}

/**
 * @brief Compute the uniform operator (discrete Laplacian) on solution fields at a given level.
 * 
 * Applies a discrete Laplacian operator to the solution fields on both leaf and intermediate cells
 * at the specified grid level. The Laplacian is computed using uniform grid spacing and considers
 * boundary conditions.
 * 
 * The residual of the Laplacian operation is stored in the corresponding residual fields.
 * 
 * @tparam kernel_mode The kernel mode controlling how the stencil is applied (`UNIFORM`, `AMR`, or `AMR_CORRECTION`).
 * @param[in] level The multigrid level at which to apply the operator.
 */
template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::operator_stencil(const level_t level) 
{
  if constexpr (kernel_mode >= KernelMode::COUNT)
    static_assert(kernel_mode < KernelMode::COUNT, "KernelMode only supports 'UNIFORM', 'AMR' or 'AMR_CORRECTION'");

  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (kernel_mode == KernelMode::UNIFORM || kernel_mode == KernelMode::AMR)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Operator", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      U.at(iCell, Iresidual) = operator_value;
    });
  }

  if constexpr (kernel_mode == KernelMode::AMR_CORRECTION)
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Operator", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t mask = Uintermediate.at(iCell, Imask);
      if (mask <= 0.) return;
      const real_t operator_value = operator_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition, mask);
      Uintermediate.at(iCell, Iresidual) = operator_value;
    });
  }
  else 
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Operator", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<KernelMode::UNIFORM>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      Uintermediate.at(iCell, Iresidual) = operator_value;
    });
  }
}

/**
  * @brief Compute the discrete Laplacian at a given cell and level.
  *
  * Evaluates the Laplacian operator for a cell by summing directional
  * second derivatives based on local stencil coefficients and boundary conditions.
  *
  * @tparam kernel_mode The computation mode controlling stencil behavior.
  * @tparam Array_t Array type for field storage.
  * @param[in] U Solution field array.
  * @param[in] Uintermediate Intermediate field array.
  * @param[in] level Multigrid level of the computation.
  * @param[in] iCell Cell index where the operator is applied.
  * @param[in] size Grid spacing in each dimension.
  * @param[in] iter_space Grid shape descriptor.
  * @param[in] boundarycondition Boundary condition types.
  * @param[in] mask Cell mask (used for intermediate correction).
  * @return Computed Laplacian value.
  */
template<class Theory_impl>
template <KernelMode kernel_mode, typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::operator_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) 
{
  real_t result(0.);
  const real_t phi_C = get_field_value(U, Uintermediate, iCell, Isolution);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    stencil_kernel<kernel_mode>(phi_L, phi_R, f_L, f_C, f_R, U, Uintermediate, level, iCell, iter_space, boundarycondition, dir, mask);
    result += (f_L*phi_L + f_C*phi_C + f_R*phi_R) / (size[dir] * size[dir]);
  }
  return result;
}


/**
  * @brief Perform Gauss–Seidel smoothing iterations at a given level.
  *
  * Applies a number of Gauss–Seidel relaxation steps on the solution
  *
  * @tparam kernel_mode Kernel mode defining smoothing behavior.
  * @param[in,out] U_ User data field.
  * @param[in] nIterations Number of smoothing iterations.
  * @param[in] level Multigrid level
  * @param[in] ghost_comm_minimal Minimal ghost communicator for data exchange.
  */
template<class Theory_impl>
template <KernelMode kernel_mode>
void Multigrid<Theory_impl>::smoothing(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal) 
{
  if constexpr (kernel_mode >= KernelMode::COUNT)
    static_assert(kernel_mode < KernelMode::COUNT, "Kernel mode support");  
  
  const bool isDistributed = pdata->foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);

  for (uint32_t i(0u); i < nIterations; i++) 
  {
    gauss_seidel<kernel_mode>(U_, level, ghost_comm_minimal);
    if (isMPILevel && i < nIterations - 1u) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comm_minimal);
  }
}

/**
  * @brief Execute one red-black Gauss–Seidel iteration at a given level.
  *
  * Performs one complete Gauss–Seidel sweep, alternating between red and black cells.
  *
  * @tparam kernel_mode Kernel mode controlling the relaxation scheme.
  * @param[in,out] U_ User data field
  * @param[in] level Multigrid level.
  * @param[in] ghost_comm_minimal Ghost communicator for MPI data exchange.
  */
template<class Theory_impl>
template< KernelMode kernel_mode > 
void Multigrid<Theory_impl>::gauss_seidel(UserData& U_, const level_t level, const GhostCommunicator& ghost_comm_minimal)
{
  const bool isDistributed = pdata->foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  gauss_seidel_color<kernel_mode, is_red>(level);
  if (isMPILevel) mesh_utils::exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comm_minimal);
  gauss_seidel_color<kernel_mode, is_black>(level); 
}

/**
  * @brief Apply a single-color Gauss–Seidel relaxation step.
  *
  * Executes the relaxation for either red or black cells depending on the template
  * parameter. Handles uniform, AMR finest, and intermediate correction modes.
  *
  * @tparam kernel_mode Kernel mode defining stencil behavior.
  * @tparam is_red True for red pass, false for black pass.
  * @param[in] level Multigrid level.
  */
template<class Theory_impl>
template< KernelMode kernel_mode, bool is_red >
void Multigrid<Theory_impl>::gauss_seidel_color(const level_t level) 
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const auto iter_space = Uintermediate.getShape();
  const uint32_t nocts1d = 1u << level;
  const Kokkos::Array<real_t, 3> size = {
        (pdata->xmax-pdata->xmin)/(nocts1d * iter_space.bx), 
        (pdata->ymax-pdata->ymin)/(nocts1d * iter_space.by), 
        (pdata->zmax-pdata->zmin)/(nocts1d * iter_space.bz)
  };
  const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition = pdata->boundarycondition;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (KernelMode::UNIFORM == kernel_mode)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Leaves>("Gauss-Seidel", iter_space, octs, 
      KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      relax_kernel<KernelMode::UNIFORM>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Intermediates>("Gauss-Seidel", iter_space, octs_intermediate, 
      KOKKOS_LAMBDA(const CellIndex& iCell) 
    {
      relax_kernel<KernelMode::UNIFORM, Intermediates>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
  }
  else if constexpr (KernelMode::AMR == kernel_mode)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Leaves>("Gauss-Seidel", iter_space, octs, 
      KOKKOS_LAMBDA(const CellIndex& iCell) 
    {
      relax_kernel<KernelMode::AMR>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Intermediates>("Gauss-Seidel", iter_space, octs_intermediate, 
      KOKKOS_LAMBDA(const CellIndex& iCell) 
    {
      relax_kernel<KernelMode::UNIFORM, Intermediates>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
  }
  else if constexpr (KernelMode::AMR_CORRECTION == kernel_mode)
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Intermediates>("Gauss-Seidel", iter_space, octs_intermediate, 
      KOKKOS_LAMBDA(const CellIndex& iCell) 
    {
      relax_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
  }
}


/**
  * @brief Perform local Gauss–Seidel relaxation update for a single cell.
  *
  * Computes the updated solution value using the local stencil and relaxation weight.
  * Supports both leaf and intermediate cells, with mask handling for corrections.
  *
  * @tparam kernel_mode Kernel mode controlling the stencil.
  * @tparam isIntermediate True if operating on intermediate cells.
  * @tparam Array_t Array type for field storage.
  * @param[in,out] U Leaf array.
  * @param[in,out] Uintermediate Intermediate array.
  * @param[in] level Multigrid level.
  * @param[in] iCell Target cell index.
  * @param[in] size Grid spacing in each direction.
  * @param[in] boundarycondition Boundary condition types.
  */
template<class Theory_impl>
template< KernelMode kernel_mode, bool isIntermediate, typename Array_t > 
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::relax_kernel(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  const auto iter_space = Uintermediate.getShape();
  constexpr real_t w_relax(1.25);

  real_t solution_update(0.), mask(0.);
  if constexpr (KernelMode::AMR_CORRECTION == kernel_mode)
  {
    mask = Uintermediate.at(iCell, Imask);
    if (mask <= 0.) return;
  }
  solution_update = update_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition, mask);
  if constexpr (isIntermediate)
  {
    real_t& solution = Uintermediate.at(iCell, Isolution);
    const real_t solution_diff = solution_update - solution;
    solution += w_relax * solution_diff;
  }
  else
  {
    real_t& solution = U.at(iCell, Isolution);
    const real_t solution_diff = solution_update - solution;
    solution += w_relax * solution_diff;
  }
}

/**
  * @brief Compute the updated solution value for a Gauss–Seidel iteration.
  *
  * Evaluates the correction term based on neighboring cell contributions and
  * stencil coefficients, producing the new relaxed value for a given cell.
  *
  * @tparam kernel_mode Kernel mode controlling stencil formulation.
  * @tparam Array_t Array type for field storage.
  * @param[in] U Leaf array.
  * @param[in] Uintermediate Intermediate array.
  * @param[in] level Multigrid level.
  * @param[in] iCell Current cell index.
  * @param[in] size Grid spacing.
  * @param[in] iter_space Grid shape descriptor.
  * @param[in] boundarycondition Boundary condition types.
  * @param[in] mask Mask value.
  * @return Updated solution value for the cell.
  */
template<class Theory_impl>
template <KernelMode kernel_mode, typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::update_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask) 
{
  real_t neighbors(0.), stencil_diag_coeff(0.);
  for ( ComponentIndex3D dir : {IX,IY,IZ} )
  {
    real_t phi_L(0.), phi_R(0.), f_L(0.), f_C(0.), f_R(0.);
    stencil_kernel<kernel_mode>(phi_L, phi_R, f_L, f_C, f_R, U, Uintermediate, level, iCell, iter_space, boundarycondition, dir, mask);
    const real_t invh2 = 1.0 / (size[dir] * size[dir]);
    neighbors += (f_L*phi_L + f_R*phi_R) * invh2;
    stencil_diag_coeff += f_C * invh2;
  }

  const real_t rhs = get_field_value(U, Uintermediate, iCell, Irhs);
  return (rhs - neighbors) / stencil_diag_coeff;
}

/**
  * @brief Compute stencil coefficients and neighbor values for a cell.
  *
  * Fills left/right field values and stencil coefficients based on the
  * current kernel mode, handling uniform, nonuniform, and correction cases.
  *
  * @tparam kernel_mode Kernel mode controlling stencil construction.
  * @tparam Array_t Array type for field storage.
  * @param[out] phi_L Left neighbor field value.
  * @param[out] phi_R Right neighbor field value.
  * @param[out] f_L Left stencil coefficient.
  * @param[out] f_C Center stencil coefficient.
  * @param[out] f_R Right stencil coefficient.
  * @param[in] U Primary field array.
  * @param[in] Uintermediate Intermediate field array.
  * @param[in] level Multigrid level.
  * @param[in] iCell Cell index.
  * @param[in] iter_space Grid shape descriptor.
  * @param[in] boundarycondition Boundary condition types.
  * @param[in] dir Direction of the stencil.
  * @param[in] mask Mask value (used in correction mode).
  */
template<class Theory_impl>
template <KernelMode kernel_mode, typename Array_t>
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::stencil_kernel(real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const ComponentIndex3D dir, const real_t mask) 
{
  constexpr bool CoarserOnLeft = true;
  constexpr bool CoarserOnRight = false;
  constexpr Kokkos::Array< VarIndex, 3 > IP = {Iphix, Iphiy, Iphiz};
  CellIndex::offset_t offset = {}; offset[dir] = -1;
  const CellIndex iCell_L = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
  offset[dir] = 1;
  const CellIndex iCell_R = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
  DYABLO_ASSERT_KOKKOS_DEBUG( iCell_L.level_diff() >= 0, "Cannot have smaller neighbor" );
  DYABLO_ASSERT_KOKKOS_DEBUG( iCell_R.level_diff() >= 0, "Cannot have smaller neighbor" );
  if constexpr (kernel_mode == KernelMode::UNIFORM)
  { 
    auto coeff = Theory_impl::uniform_stencil_coeff();
    f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
    phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
    phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
  }
  if constexpr (kernel_mode == KernelMode::AMR)
  {
    if (CellIndex::BIGGER == iCell_L.status)
    {
      auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnLeft>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      phi_L = U.at(iCell, IP[dir]);
      phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
    }
    else if (CellIndex::BIGGER == iCell_R.status)
    {
      auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnRight>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
      phi_R = U.at(iCell, IP[dir]);
    }
    else
    {
      auto coeff = Theory_impl::uniform_stencil_coeff();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      phi_L = get_field_value(U, Uintermediate, iCell_L, Isolution);
      phi_R = get_field_value(U, Uintermediate, iCell_R, Isolution);
    }
  }
  else if constexpr (kernel_mode == KernelMode::AMR_CORRECTION)
  {
    real_t a(1.), b(1.);
    if (!iCell_L.iOct.isIntermediate)
    {
      auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnLeft>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      phi_L = 0.0;
      phi_R = Uintermediate.at(iCell_R, Isolution);
    }
    else if (!iCell_R.iOct.isIntermediate)
    {
      auto coeff = Theory_impl::template nonuniform_stencil_coeff<CoarserOnRight>();
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
      phi_L = Uintermediate.at(iCell_L, Isolution);
      phi_R = 0.0;
    }
    else
    {
      const real_t neighbor_mask_L = Uintermediate.at(iCell_L, Imask);
      const real_t neighbor_mask_R = Uintermediate.at(iCell_R, Imask);
      if (neighbor_mask_L <= 0.) 
      {
        a = mask / (mask - neighbor_mask_L);
        phi_L = 0.0;
      } //else if (neighbor_mask_L < 1) a = 1;  // First-order reconstruction 
      else 
      {
        a = 1.0;
        phi_L = Uintermediate.at(iCell_L, Isolution);
      }
      if (neighbor_mask_R <= 0.) 
      {
        b = mask / (mask - neighbor_mask_R);
        phi_R = 0.0;
      } //else if (neighbor_mask_R < 1) b = 1;  // First-order reconstruction 
      else 
      {
        b = 1.0;
        phi_R = Uintermediate.at(iCell_R, Isolution);
      }
      auto coeff = Theory_impl::asymmetric_stencil_coeff(a, b);
      f_L = coeff[0]; f_C = coeff[1]; f_R = coeff[2];
    }
  }
  if ( BC_ABSORBING == boundarycondition[dir] && iCell_L.is_boundary() ) phi_L = 0;
  if ( BC_ABSORBING == boundarycondition[dir] && iCell_R.is_boundary() ) phi_R = 0;
}


/**
  * @brief Retrieve a field value from the appropriate data array.
  *
  * Returns the variable value from either the main or intermediate field,
  * depending on the cell’s hierarchy level.
  *
  * @tparam Array_t Array type for field storage.
  * @param[in] U Leaf array.
  * @param[in] Uintermediate Intermediate array.
  * @param[in] iCell Cell index.
  * @param[in] var_index Field variable index.
  * @return Requested field value.
  */
template<class Theory_impl>
template<typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::get_field_value(const Array_t& U, const Array_t& Uintermediate, const CellIndex& iCell, const VarIndex var_index)
{
  return iCell.iOct.isIntermediate ? Uintermediate.at(iCell, var_index) : U.at(iCell, var_index);
}


} //namespace dyablo 
