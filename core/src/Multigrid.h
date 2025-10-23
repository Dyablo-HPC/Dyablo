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
  void V_cycle_uniform(UserData& U_, const level_t level, const GhostCommPair& ghost_comms);
  void V_cycle_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms);
  real_t residual_norm(const level_t level);
  real_t truncation_norm(const level_t level);
  bool check_parents();
  bool check_neighbors();

  template< typename T, size_t N > void reduce_nonMPI_levels(const level_t first_mpi_multigrid_level, const Kokkos::Array<T, N>& iFields);

  template <KernelMode kernel_mode> void smoothing(UserData& U_, const uint32_t nIterations, const level_t level, const GhostCommunicator& ghost_comm_minimal);                 
  template<KernelMode kernel_mode> void operator_stencil(const level_t level);
  template<KernelMode kernel_mode> void residual(const level_t level); 
  template< KernelMode kernel_mode > void gauss_seidel(UserData& U_, const level_t level, const GhostCommunicator& ghost_comm_minimal);
  template< KernelMode kernel_mode, bool is_red > void gauss_seidel_color(const level_t level);
  template< KernelMode kernel_mode, bool isIntermediate_ = (kernel_mode == KernelMode::INTERMEDIATE_CORRECTION), typename Array_t > KOKKOS_INLINE_FUNCTION static void relax_kernel(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition); 
  template <KernelMode kernel_mode, typename Array_t> KOKKOS_INLINE_FUNCTION static real_t update_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask = 0.);
  template <KernelMode kernel_mode, typename Array_t> KOKKOS_INLINE_FUNCTION static real_t operator_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const real_t mask = 0.); 
  template <KernelMode kernel_mode, typename Array_t> KOKKOS_INLINE_FUNCTION static void stencil_kernel(real_t& phi_L, real_t& phi_R, real_t& f_L, real_t& f_C, real_t& f_R, const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Shape_t& iter_space, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition, const ComponentIndex3D dir, const real_t mask = 0.); 
  
  template<typename Array_t> KOKKOS_INLINE_FUNCTION static real_t get_field_value(const Array_t& U, const Array_t& Uintermediate, const CellIndex& iCell, const VarIndex var_index);

  void compute_mask(UserData& U_, const level_t level_min, const level_t level_max, const GhostCommPair& ghost_comms);
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static real_t average_8bigger_neighbors(const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Shape_t& iter_space, ForeachCell::CellIndex::offset_t offset);
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static real_t get_neighbor_value(const Array_t& U, const Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Shape_t& iter_space, const ForeachCell::CellIndex::offset_t offset);
  void compute_coarse_fine_transition(level_t level);
  template< typename Array_t > KOKKOS_INLINE_FUNCTION static real_t prolongation_from_children_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level_p, const ForeachCell::CellIndex& iCell, const Shape_t& iter_space); 
  template <Target target> void prolongation_from_children(const level_t level);

  template <Target target, class GhostComm > static void exchange_ghosts_at_level(UserData& U_, const uint8_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm);
  template <Target target, class GhostComm > static void reduce_ghosts_at_level(UserData& U_, const uint8_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm); 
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
  m_theory.template restriction_from_children<Target::BOTH>(level_coarse - 1, level_coarse, kokkos_array<int>(Isolution, Iresidual), kokkos_array<int>(Isolution, Irhs));
  if (pdata->first_mpi_multigrid_level == level_coarse)
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Isolution, Irhs));
  else
  {
    reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level_coarse - 1, {"rhs", "solution"}, ghost_comms.blockwide);
    exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level_coarse - 1, {"solution"}, ghost_comms.minimal);
  }
  operator_stencil<KernelMode::UNIFORM>(level_coarse - 1);
  real_t truncation = truncation_norm(level_coarse - 1);
  if (pdata->first_mpi_multigrid_level == level_coarse)
    truncation /= Kokkos::sqrt(foreach_cell.get_amr_mesh().getNproc());
  const real_t threshold = epsilon * truncation;

  do
  { 
    m_theory.template fill_multigrid_fields<Target::ALL_INTERMEDIATES>(0, level_coarse - 1, kokkos_array<int>(Irhs), kokkos_array<real_t>(0.));
    V_cycle_uniform(U_, level_coarse, ghost_comms);
    residual<KernelMode::UNIFORM>(level_coarse);
    residual_value = residual_norm(level_coarse);
    if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", level_coarse, residual_value, threshold);
  } while (residual_value > threshold);

  m_theory.template copy_multigrid_fields<Target::ALL>(level_coarse, level_coarse, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  
  if (mpi_rank == 0) printf("AMR Multigrid\n");

  for (level_t ilevel = level_coarse+1; ilevel <= global_level_max_found; ilevel++) 
  {
    compute_coarse_fine_transition(ilevel);
    prolongation_from_children<Target::BOTH>(ilevel); // TODO: if we keep intermediate levels, maybe just copy?
    exchange_ghosts_at_level<Target::BOTH>(U_, ilevel, {"solution"}, ghost_comms.minimal);
    compute_mask(U_, std::max(0, ilevel - 4), ilevel, ghost_comms);

    // Truncation
    operator_stencil<KernelMode::AMR_FINEST>(ilevel);
    m_theory.template fill_multigrid_fields<Target::ALL_INTERMEDIATES>(ilevel - 1, ilevel - 1, kokkos_array<int>(Isolution, Irhs, Iresidual) , kokkos_array<real_t>(0., 0., 0.));
    m_theory.template restriction_from_children<Target::BOTH>(ilevel - 1, ilevel, kokkos_array<int>(Isolution, Iresidual), kokkos_array<int>(Isolution, Irhs));
    reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, ilevel - 1, {"rhs", "solution"}, ghost_comms.blockwide);
    exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, ilevel - 1, {"solution"}, ghost_comms.minimal);
    operator_stencil<KernelMode::INTERMEDIATE_CORRECTION>(ilevel - 1);
    const real_t truncation = truncation_norm(ilevel - 1);
    const real_t threshold = epsilon * truncation;

    do
    { 
      m_theory.template fill_multigrid_fields<Target::ALL>(std::max(0, ilevel - 4), ilevel - 1, kokkos_array<int>(Isolution, Irhs, Iresidual), kokkos_array<real_t>(0., 0., 0.));
      V_cycle_amr(U_, ilevel, ilevel, ghost_comms);
      residual<KernelMode::AMR_FINEST>(ilevel);
      residual_value = residual_norm(ilevel);
      if (mpi_rank == 0) printf("Level %d, | Residual = %.8e | Threshold = %.8e |\n", ilevel, residual_value, threshold);
    } while (residual_value > threshold);
    
    m_theory.template copy_multigrid_fields<Target::ALL>(ilevel, ilevel, kokkos_array<int>(Isolution), kokkos_array<int>(Ifield));
  }
}

/**
 * @brief Perform a multigrid V-cycle smoothing on a uniform grid at a given level.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. The behavior adapts depending on whether
 * the current level is the coarsest level or not.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] level The current multigrid level on which to perform the V-cycle.
 * @param[in] ghost_comm_minimal Ghost communicator for minimal data exchanges during smoothing and residual calculation.
 * @param[in] ghost_comm_blockwide Ghost communicator for block-wide data exchanges at coarser levels.
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::V_cycle_uniform(UserData& U_, const level_t level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  
  if (level == pdata->level_coarse)
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);
    residual<KernelMode::UNIFORM>(level);
    if (isMPILevel) exchange_ghosts_at_level<Target::LEAVES>(U_, level, {"res"}, ghost_comms.minimal);
  } 
  else 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.minimal);
    residual<KernelMode::UNIFORM>(level);
  }
  if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"res"}, ghost_comms.minimal);  

  if (level == pdata->level_coarse) 
    m_theory.template restriction_from_children<Target::BOTH>(level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  else
    m_theory.template restriction_from_children<Target::INTERMEDIATES>(level - 1, level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));

  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs));
  else if (isMPILevel)
  {
    reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.blockwide);
    exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(level - 1);

  if (level == 1) 
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npre, level - 1, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level - 1, {"solution"}, ghost_comms.blockwide);
  }
  else V_cycle_uniform(U_, level - 1, ghost_comms);
    
  if (level == pdata->level_coarse)
    prolongation_from_children<Target::BOTH>(level);
  else 
    prolongation_from_children<Target::INTERMEDIATES>(level);

  if (isMPILevel) exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comms.minimal);

  if (level == pdata->level_coarse)
  {
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::LEAVES>(U_, level, {"solution"}, ghost_comms.minimal);
  } 
  else 
    smoothing<KernelMode::UNIFORM>(U_, pdata->Npost, level, ghost_comms.minimal);
  
  if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"solution"}, ghost_comms.blockwide);
}


/**
 * @brief Perform a multigrid V-cycle on an Adaptive Mesh Refinement (AMR) hierarchy.
 * 
 * This function recursively applies pre- and post-smoothing steps, computes residuals,
 * performs restriction and prolongation operations between AMR levels, and handles MPI ghost
 * data exchanges for distributed memory parallelism. The behavior differs depending on whether
 * the current level is the finest AMR level or an intermediate level.
 * 
 * @param[in] U_ Reference to the user data containing solution and residual arrays.
 * @param[in] current_level The current multigrid AMR level to process.
 * @param[in] finest_level The finest AMR level in the hierarchy.
 * @param[in] ghost_comm_minimal Ghost communicator for minimal data exchanges during smoothing and residual calculation.
 * @param[in] ghost_comm_blockwide Ghost communicator for block-wide data exchanges at coarser AMR levels.
 */
template<class Theory_impl>
void Multigrid<Theory_impl>::V_cycle_amr(UserData& U_, const level_t current_level, const level_t finest_level, const GhostCommPair& ghost_comms) 
{  
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  const bool isDistributed = foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isFirstMPILevel = isDistributed && (current_level == pdata->first_mpi_multigrid_level);
  const bool isMPILevel = isDistributed && (current_level >= pdata->first_mpi_multigrid_level);

  // Full Multigrid

  if ( current_level == finest_level ) 
  {
    smoothing<KernelMode::AMR_FINEST>(U_, pdata->Npre, current_level, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
    residual<KernelMode::AMR_FINEST>(current_level);
    if (isMPILevel) exchange_ghosts_at_level<Target::LEAVES>(U_, current_level, {"res"}, ghost_comms.minimal);
  } 
  else 
  {
    smoothing<KernelMode::INTERMEDIATE_CORRECTION>(U_, pdata->Npre, current_level, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
    residual<KernelMode::INTERMEDIATE_CORRECTION>(current_level);
  }
  if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"res"}, ghost_comms.minimal);
  
  if ( current_level == finest_level ) 
    m_theory.template restriction_from_children<Target::BOTH>(current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));
  else
    m_theory.template restriction_from_children<Target::INTERMEDIATES>(current_level - 1, current_level, kokkos_array<int>(Iresidual), kokkos_array<int>(Irhs));


  if (isFirstMPILevel) 
    reduce_nonMPI_levels(pdata->first_mpi_multigrid_level - 1, kokkos_array<int>(Irhs)); 
  else if (isMPILevel)
  {
    reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.blockwide);
    exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"rhs"}, ghost_comms.minimal);
  }

  m_theory.template initialise_lhs_from_rhs<Target::ALL_INTERMEDIATES>(current_level - 1);

  if ( std::max(0, finest_level - 3) == current_level ) 
  { // TODO: finest - 2 seems to works aswell for spherical symmetry. Check for more realistic cases
    smoothing<KernelMode::INTERMEDIATE_CORRECTION>(U_, pdata->Npre, current_level - 1, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level - 1, {"solution"}, ghost_comms.blockwide);
  } else V_cycle_amr(U_, current_level - 1, finest_level, ghost_comms); 
  
  if ( current_level == finest_level ) 
  {
    prolongation_from_children<Target::BOTH>(current_level);
    if (isMPILevel) exchange_ghosts_at_level<Target::BOTH>(U_, current_level, {"solution"}, ghost_comms.minimal);
    smoothing<KernelMode::AMR_FINEST>(U_, pdata->Npost, current_level, ghost_comms.minimal);
    if (isMPILevel) exchange_ghosts_at_level<Target::LEAVES>(U_, current_level, {"solution"}, ghost_comms.minimal);
  } 
  else 
  {
    prolongation_from_children<Target::INTERMEDIATES>(current_level);
    if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.minimal);
    smoothing<KernelMode::INTERMEDIATE_CORRECTION>(U_, pdata->Npost, current_level, ghost_comms.minimal);
  }   
  if (isMPILevel) exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, current_level, {"solution"}, ghost_comms.blockwide); 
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
template<class Theory_impl>
template< typename Array_t >
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::get_neighbor_value(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Shape_t& iter_space, const CellIndex::offset_t offset)
{
  const CellIndex iCell_n = iCell.getNeighbor_ghost_at_level(level, offset, iter_space);
  return iCell_n.iOct.isIntermediate ? Uintermediate.at( iCell_n, Isolution ) : U.at( iCell_n, Isolution ); 
}

/**
 * @brief Perform first-order prolongation (interpolation) from parent cells.
 * 
 * @tparam target Specifies whether to apply the prolongation to LEAVES, INTERMEDIATES, BOTH, or ALL relevant cell types.
 * 
 * @param level The level from which the child (fine) cells will receive interpolated data from their parent (coarser) cells.
 */
template<class Theory_impl>
template< typename Array_t >
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::prolongation_from_children_kernel(const Array_t& U, const Array_t& Uintermediate, const level_t level, const CellIndex& iCell, const Shape_t& iter_space) 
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
  const real_t tmp001 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {0, 0, shift_z});
  const real_t tmp010 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {0, shift_y, 0});
  const real_t tmp100 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, 0, 0});
  const real_t tmp011 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {0, shift_y, shift_z});
  const real_t tmp101 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, 0, shift_z});
  const real_t tmp110 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, shift_y, 0});
  const real_t tmp111 = get_neighbor_value(U, Uintermediate, level_p, iCell_p, iter_space, {shift_x, shift_y, shift_z});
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
template<class Theory_impl>
template <Target target>
void Multigrid<Theory_impl>::prolongation_from_children(const level_t level) 
{
  auto& U = pdata->U;
  auto& Uintermediate = pdata->Uintermediate;
  const auto iter_space = Uintermediate.getShape();
  const ForeachCell& foreach_cell = pdata->foreach_cell;
  constexpr bool nonGhosts = false;
  constexpr bool Leaves = false;
  constexpr bool Intermediates = true;

  if constexpr (target == Target::LEAVES || target == Target::BOTH || target == Target::ALL_LEAVES || target == Target::ALL) 
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>( "Prolongation", iter_space, octs,
      KOKKOS_LAMBDA( const CellIndex& iCell)
    {
      const real_t result = prolongation_from_children_kernel(U, Uintermediate, level, iCell, iter_space);
      U.at(iCell, Isolution) += result;
    }); 
  }

  if constexpr (target == Target::INTERMEDIATES || target == Target::BOTH || target == Target::ALL_INTERMEDIATES || target == Target::ALL) 
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Prolongation", iter_space, octs_intermediate,
      KOKKOS_LAMBDA( const CellIndex& iCell)
    {
      const real_t result = prolongation_from_children_kernel(U, Uintermediate, level, iCell, iter_space);
      Uintermediate.at(iCell, Isolution) += result;
    }); 
  }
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
 * @param ghost_comm_minimal   Ghost communicator for minimal communication between MPI ranks.
 * @param ghost_comm_blockwide Ghost communicator for block-wide communication between MPI ranks.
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
  m_theory.template fill_multigrid_fields<Target::ALL>(level_max, level_max, kokkos_array<int>(Imask), kokkos_array<real_t>(1));
  m_theory.template fill_multigrid_fields<Target::BOTH>(level_min_mpi, level_max - 1, kokkos_array<int>(Imask), kokkos_array<real_t>(-1));
  m_theory.template fill_multigrid_fields<Target::BOTH_GHOSTS>(level_min_mpi, level_max - 1, kokkos_array<int>(Imask), kokkos_array<real_t>(0));

  if (has_non_mpi_levels)
  {
    const real_t mpi_size = foreach_cell.get_amr_mesh().getNproc();
    const real_t mask_initial = -1. / mpi_size; // Used to ensure that when reducing over all MPI, we find -1 by default.
    m_theory.template fill_multigrid_fields<Target::INTERMEDIATES>(first_mpi_multigrid_level - 1, first_mpi_multigrid_level - 1, kokkos_array<int>(Imask), kokkos_array<real_t>(mask_initial));
    m_theory.template fill_multigrid_fields<Target::INTERMEDIATES>(level_min, first_mpi_multigrid_level - 2, kokkos_array<int>(Imask), kokkos_array<real_t>(0.));    
  }

  // Compute mask on leaves
  const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level_max);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>( "Mask on domain", iter_space, octs,
    KOKKOS_LAMBDA( CellIndex& iCell)
  {
    Theory_impl::accumulate_up_tree(Uintermediate, iCell, iter_space, level_min_mpi - 1, level_max, kokkos_array<real_t>(2.0 * inv_ns), inv_ns, kokkos_array<int>(Imask));
  });
  // Compute mask on intermediate cells
  const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level_max);
  foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>( "Mask on domain", iter_space, octs_intermediate,
    KOKKOS_LAMBDA( CellIndex& iCell)
  {
    Theory_impl::accumulate_up_tree(Uintermediate, iCell, iter_space, level_min_mpi - 1, level_max, kokkos_array<real_t>(2.0 * inv_ns), inv_ns, kokkos_array<int>(Imask));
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
        Theory_impl::accumulate_up_tree(Uintermediate, iCell, iter_space, level_min, first_mpi_multigrid_level - 1, kokkos_array<real_t>(Uintermediate.at(iCell, Imask) * inv_ns), inv_ns, kokkos_array<int>(Imask));
      });
    }
  }
  // MPI Communications at each level
  for (level_t level(level_max - 1); level >= level_min_mpi; level--) 
  {
    reduce_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"mask"}, ghost_comms.blockwide);
    exchange_ghosts_at_level<Target::INTERMEDIATES>(U_, level, {"mask"}, ghost_comms.minimal); 
  }
}

/**
 * @brief Interpolates all the contributions at a fine-coarse grid boundary using coarser neighbors.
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
      result += tmp[counter]*get_neighbor_value(U, Uintermediate, level_p, iCell_parent, iter_space, shift);
    }
    counter++;
  }
  return result; 
}

template<class Theory_impl>
template <Target target, class GhostComm >
void Multigrid<Theory_impl>::exchange_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm)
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

template<class Theory_impl>
template <Target target, class GhostComm >
void Multigrid<Theory_impl>::reduce_ghosts_at_level(UserData& U_, const level_t level, const std::vector< std::string >& exchange_vars, GhostComm& ghost_comm)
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

/**
 * @brief Residual on a uniform grid.
 * 
 * Computes the residual of a Poisson equation on a uniform grid.
 * 
 * @tparam target The target grid cells to operate on (LEAVES, INTERMEDIATES, or BOTH).
 * 
 * @param[in] level The grid level.
 * @param[in] U The data array to read solution and RHS values from (leaf cells).
 * @param[in] Uintermediate The data array to read solution and RHS values from (intermediate cells).
 * @param[in] boundarycondition Array of boundary condition types for each spatial direction.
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

  if constexpr (kernel_mode == KernelMode::UNIFORM || kernel_mode == KernelMode::AMR_FINEST)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Residual", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      U.at(iCell, Iresidual) = U.at(iCell, Irhs) - operator_value;
    });
  }

  if constexpr (kernel_mode == KernelMode::INTERMEDIATE_CORRECTION)
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Intermediates>("Residual", iter_space, octs_intermediate,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t mask = Uintermediate.at(iCell, Imask);
      if (mask <= 0.0) return;
      const real_t operator_value = operator_kernel<KernelMode::INTERMEDIATE_CORRECTION>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition, mask);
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
 * @param[in] level The multigrid level at which to apply the operator.
 * 
 * @note
 * - This function reads from the solution fields `pdata->U` and `pdata->Uintermediate`.
 * - The residual results are written to the fields `Iresidual` in both `pdata->U` (leaves) and
 *   `pdata->Uintermediate` (intermediate cells).
 */
template<class Theory_impl>
template<KernelMode kernel_mode>
void Multigrid<Theory_impl>::operator_stencil(const level_t level) 
{
  if constexpr (kernel_mode >= KernelMode::COUNT)
    static_assert(kernel_mode < KernelMode::COUNT, "KernelMode only supports 'UNIFORM', 'AMR_FINEST' or 'INTERMEDIATE_CORRECTION'");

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

  if constexpr (kernel_mode == KernelMode::UNIFORM || kernel_mode == KernelMode::AMR_FINEST)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_cell_in_octants<nonGhosts, Leaves>("Operator", iter_space, octs,
      KOKKOS_LAMBDA(const CellIndex & iCell)
    {
      const real_t operator_value = operator_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, iter_space, boundarycondition);
      U.at(iCell, Iresidual) = operator_value;
    });
  }

  if constexpr (kernel_mode == KernelMode::INTERMEDIATE_CORRECTION)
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
    if (isMPILevel && i < nIterations - 1u) exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comm_minimal);
  }
}

template<class Theory_impl>
template< KernelMode kernel_mode > 
void Multigrid<Theory_impl>::gauss_seidel(UserData& U_, const level_t level, const GhostCommunicator& ghost_comm_minimal)
{
  const bool isDistributed = pdata->foreach_cell.get_amr_mesh().getNproc() > 1;
  const bool isMPILevel = isDistributed && (level >= pdata->first_mpi_multigrid_level);
  constexpr bool is_red = true;
  constexpr bool is_black = false;
  gauss_seidel_color<kernel_mode, is_red>(level);
  if (isMPILevel) exchange_ghosts_at_level<Target::BOTH>(U_, level, {"solution"}, ghost_comm_minimal);
  gauss_seidel_color<kernel_mode, is_black>(level); 
}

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
  else if constexpr (KernelMode::AMR_FINEST == kernel_mode)
  {
    const auto octs = pdata->octree_by_level.template get_subview_octs<Target::LEAVES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Leaves>("Gauss-Seidel", iter_space, octs, 
      KOKKOS_LAMBDA(const CellIndex& iCell) 
    {
      relax_kernel<KernelMode::AMR_FINEST>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Intermediates>("Gauss-Seidel", iter_space, octs_intermediate, 
      KOKKOS_LAMBDA(const CellIndex& iCell) 
    {
      relax_kernel<KernelMode::UNIFORM, Intermediates>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
  }
  else if constexpr (KernelMode::INTERMEDIATE_CORRECTION == kernel_mode)
  {
    const auto octs_intermediate = pdata->octree_by_level.template get_subview_octs<Target::INTERMEDIATES>(level);
    foreach_cell.foreach_gauss_seidel_cell_in_octants<is_red, nonGhosts, Intermediates>("Gauss-Seidel", iter_space, octs_intermediate, 
      KOKKOS_LAMBDA(const CellIndex& iCell) 
    {
      relax_kernel<kernel_mode>(U, Uintermediate, level, iCell, size, boundarycondition);
    });
  }
}

template<class Theory_impl>
template< KernelMode kernel_mode, bool isIntermediate, typename Array_t > 
KOKKOS_INLINE_FUNCTION
void Multigrid<Theory_impl>::relax_kernel(Array_t& U, Array_t& Uintermediate, const level_t level, const ForeachCell::CellIndex& iCell, const Kokkos::Array<real_t, 3>& size, const Kokkos::Array<BoundaryConditionType, 3>& boundarycondition) 
{
  const auto iter_space = Uintermediate.getShape();
  constexpr real_t w_relax(1.25);

  real_t solution_update(0.), mask(0.);
  if constexpr (KernelMode::INTERMEDIATE_CORRECTION == kernel_mode)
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
  if constexpr (kernel_mode == KernelMode::AMR_FINEST)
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
  else if constexpr (kernel_mode == KernelMode::INTERMEDIATE_CORRECTION)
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

template<class Theory_impl>
template<typename Array_t>
KOKKOS_INLINE_FUNCTION
real_t Multigrid<Theory_impl>::get_field_value(const Array_t& U, const Array_t& Uintermediate, const CellIndex& iCell, const VarIndex var_index)
{
  return iCell.iOct.isIntermediate ? Uintermediate.at(iCell, var_index) : U.at(iCell, var_index);
}


} //namespace dyablo 
